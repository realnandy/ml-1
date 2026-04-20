"""
Plotly-based Visualization Module for Warehouse RL Dashboard.

Creates interactive, presentation-ready charts and grid visualizations
using a consistent dark theme with the warehouse color palette.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─── Color Palette ───────────────────────────────────────────────────────────
COLORS = {
    'bg':            '#0E1117',
    'card_bg':       '#1A1F2B',
    'grid_bg':       '#151B28',
    'empty':         '#1E2536',
    'static_obs':    '#3D1F1F',
    'dynamic_obs':   '#3D2E1F',
    'start':         '#1F3D2E',
    'goal':          '#1F2E3D',
    'agent':         '#FF6B35',
    'path':          '#00D4AA',
    'primary':       '#FF6B35',
    'secondary':     '#00D4AA',
    'accent':        '#7B68EE',
    'success':       '#00C853',
    'warning':       '#FFD600',
    'error':         '#FF1744',
    'text':          '#FAFAFA',
    'text_dim':      '#8892A0',
    'grid_line':     '#2A3244',
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor=COLORS['bg'],
    plot_bgcolor=COLORS['card_bg'],
    font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS['text'], size=13),
    margin=dict(l=40, r=40, t=50, b=40),
)

CELL_COLORS_MAP = {
    0: COLORS['empty'],         # EMPTY
    1: COLORS['static_obs'],    # STATIC_OBSTACLE
    2: COLORS['dynamic_obs'],   # DYNAMIC_OBSTACLE
    3: COLORS['start'],         # START
    4: COLORS['goal'],          # GOAL
}

CELL_LABELS = {
    0: '',
    1: '🧱',
    2: '⚡',
    3: '🤖',
    4: '🎯',
}


def _base_layout(title="", height=500, **kwargs):
    """Create a base Plotly layout with dark theme."""
    layout = dict(**PLOTLY_LAYOUT)
    layout['title'] = dict(text=title, font=dict(size=18, color=COLORS['text']), x=0.5)
    layout['height'] = height
    layout.update(kwargs)
    return layout


# ═══════════════════════════════════════════════════════════════════════════════
#  GRID VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_grid_figure(env, agent_pos=None, path=None, title="Warehouse Grid",
                       show_coords=True, height=550):
    """
    Create an interactive Plotly figure of the warehouse grid.
    
    Parameters
    ----------
    env : WarehouseEnv
        The environment to visualize.
    agent_pos : tuple or None
        If provided, show agent at this position instead of env.agent_pos.
    path : list or None
        List of (row, col) for drawing a path overlay.
    title : str
        Figure title.
    show_coords : bool
        Whether to show coordinate labels.
    height : int
        Figure height in pixels.
    """
    grid = env.get_grid()
    n = env.grid_size
    pos = agent_pos if agent_pos is not None else env.agent_pos
    
    fig = go.Figure()
    
    # ── Draw grid cells ───────────────────────────────────────────────────
    for r in range(n):
        for c in range(n):
            cell_type = int(grid[r, c])
            color = CELL_COLORS_MAP.get(cell_type, COLORS['empty'])
            
            # Highlight agent position
            if (r, c) == pos and cell_type not in (3, 4):
                color = COLORS['agent']
            
            fig.add_shape(
                type="rect",
                x0=c - 0.45, x1=c + 0.45,
                y0=(n - 1 - r) - 0.45, y1=(n - 1 - r) + 0.45,
                fillcolor=color,
                line=dict(color=COLORS['grid_line'], width=1.5),
                layer="below",
            )
    
    # ── Draw path if provided ─────────────────────────────────────────────
    if path and len(path) > 1:
        path_x = [c for _, c in path]
        path_y = [n - 1 - r for r, _ in path]
        fig.add_trace(go.Scatter(
            x=path_x, y=path_y,
            mode='lines+markers',
            line=dict(color=COLORS['path'], width=3, dash='dot'),
            marker=dict(size=6, color=COLORS['path'], symbol='circle'),
            name='Path',
            hoverinfo='text',
            text=[f"Step {i}: ({r},{c})" for i, (r, c) in enumerate(path)],
        ))
    
    # ── Cell labels / icons ───────────────────────────────────────────────
    annotations = []
    for r in range(n):
        for c in range(n):
            cell_type = int(grid[r, c])
            label = CELL_LABELS.get(cell_type, '')
            
            if (r, c) == pos:
                label = '🤖'
            elif (r, c) == env.goal:
                label = '🎯'
            elif (r, c) == env.start and (r, c) != pos:
                label = '🏁'
            
            if label:
                annotations.append(dict(
                    x=c, y=n - 1 - r,
                    text=label, showarrow=False,
                    font=dict(size=max(14, 28 - n), color=COLORS['text']),
                ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(
            range=[-0.6, n - 0.4],
            showgrid=False, zeroline=False,
            tickmode='array' if show_coords else 'linear',
            tickvals=list(range(n)) if show_coords else [],
            ticktext=[str(i) for i in range(n)] if show_coords else [],
            title="Column",
            constrain='domain',
        ),
        yaxis=dict(
            range=[-0.6, n - 0.4],
            showgrid=False, zeroline=False,
            tickmode='array' if show_coords else 'linear',
            tickvals=list(range(n)) if show_coords else [],
            ticktext=[str(n - 1 - i) for i in range(n)] if show_coords else [],
            title="Row",
            scaleanchor="x", scaleratio=1,
        ),
        annotations=annotations,
        showlegend=bool(path),
    )
    
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  Q-VALUE HEATMAP
# ═══════════════════════════════════════════════════════════════════════════════

def create_qvalue_heatmap(agent, grid_size, env=None, title="Q-Value Heatmap", height=500):
    """
    Create a heatmap showing the maximum Q-value at each grid cell.
    """
    q_grid = agent.get_max_q_grid(grid_size)
    # Flip for display (row 0 at top)
    q_display = q_grid[::-1]
    
    # Create custom text with Q-values
    text_matrix = []
    for r in range(grid_size):
        row_text = []
        for c in range(grid_size):
            actual_r = grid_size - 1 - r
            val = q_grid[actual_r, c]
            row_text.append(f"({actual_r},{c})<br>Q={val:.1f}")
        text_matrix.append(row_text)
    
    fig = go.Figure(data=go.Heatmap(
        z=q_display,
        text=text_matrix,
        texttemplate="%{text}",
        textfont=dict(size=10, color='white'),
        colorscale=[
            [0.0, '#0D1B2A'],
            [0.2, '#1B2838'],
            [0.4, '#2A4858'],
            [0.6, '#3D7B8A'],
            [0.8, '#00D4AA'],
            [1.0, '#00FFC8'],
        ],
        colorbar=dict(
            title=dict(text="Max Q", font=dict(color=COLORS['text'])),
            tickfont=dict(color=COLORS['text']),
        ),
        hoverongaps=False,
    ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(
            title="Column",
            tickmode='array',
            tickvals=list(range(grid_size)),
            showgrid=False,
        ),
        yaxis=dict(
            title="Row",
            tickmode='array',
            tickvals=list(range(grid_size)),
            ticktext=[str(grid_size - 1 - i) for i in range(grid_size)],
            showgrid=False,
        ),
    )
    
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  POLICY VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_policy_grid(agent, grid_size, env=None, title="Learned Policy", height=550):
    """
    Visualize the learned policy with arrows showing the best action per cell.
    """
    ACTION_ARROWS = ['↑', '↓', '←', '→']
    policy = agent.get_policy(grid_size)
    q_grid = agent.get_max_q_grid(grid_size)
    n = grid_size
    
    fig = go.Figure()
    
    obstacles = set()
    if env is not None:
        obstacles = env.get_all_obstacles()
    
    # Draw cells
    for r in range(n):
        for c in range(n):
            if env and (r, c) in obstacles:
                color = COLORS['static_obs']
            elif env and (r, c) == env.goal:
                color = COLORS['goal']
            elif env and (r, c) == env.start:
                color = COLORS['start']
            else:
                # Color intensity based on Q-value
                norm_q = 0
                if q_grid.max() != q_grid.min():
                    norm_q = (q_grid[r, c] - q_grid.min()) / (q_grid.max() - q_grid.min())
                r_c = int(30 + norm_q * 20)
                g_c = int(37 + norm_q * 80)
                b_c = int(54 + norm_q * 100)
                color = f'rgb({r_c},{g_c},{b_c})'
            
            fig.add_shape(
                type="rect",
                x0=c - 0.45, x1=c + 0.45,
                y0=(n - 1 - r) - 0.45, y1=(n - 1 - r) + 0.45,
                fillcolor=color,
                line=dict(color=COLORS['grid_line'], width=1.5),
                layer="below",
            )
    
    # Add arrows / labels
    annotations = []
    for r in range(n):
        for c in range(n):
            if env and (r, c) == env.goal:
                text = '🎯'
                font_size = max(14, 28 - n)
            elif env and (r, c) == env.start:
                text = '🏁'
                font_size = max(14, 28 - n)
            elif env and (r, c) in obstacles:
                text = '🧱'
                font_size = max(12, 22 - n)
            elif (r, c) in policy:
                text = ACTION_ARROWS[policy[(r, c)]]
                font_size = max(16, 32 - n)
            else:
                text = '·'
                font_size = 14
            
            annotations.append(dict(
                x=c, y=n - 1 - r,
                text=text, showarrow=False,
                font=dict(size=font_size, color=COLORS['text']),
            ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(
            range=[-0.6, n - 0.4], showgrid=False, zeroline=False,
            tickmode='array', tickvals=list(range(n)),
            title="Column", constrain='domain',
        ),
        yaxis=dict(
            range=[-0.6, n - 0.4], showgrid=False, zeroline=False,
            tickmode='array', tickvals=list(range(n)),
            ticktext=[str(n - 1 - i) for i in range(n)],
            title="Row", scaleanchor="x", scaleratio=1,
        ),
        annotations=annotations,
        showlegend=False,
    )
    
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  TRAINING CURVES
# ═══════════════════════════════════════════════════════════════════════════════

def create_reward_curve(history, algorithm_name="Agent", title="Episode Rewards", height=400):
    """Create a reward curve with raw values and moving average."""
    if not history:
        return _empty_figure(title, height)
    
    episodes = list(range(1, len(history) + 1))
    rewards = [ep['total_reward'] for ep in history]
    
    # Moving average
    window = max(5, len(history) // 10)
    ma = _moving_average(rewards, window)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=episodes, y=rewards,
        mode='lines', name='Raw Reward',
        line=dict(color=COLORS['primary'], width=1),
        opacity=0.3,
    ))
    
    fig.add_trace(go.Scatter(
        x=episodes, y=ma,
        mode='lines', name=f'Moving Avg ({window})',
        line=dict(color=COLORS['primary'], width=3),
    ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(title="Episode", gridcolor=COLORS['grid_line']),
        yaxis=dict(title="Total Reward", gridcolor=COLORS['grid_line']),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    
    return fig


def create_steps_curve(history, algorithm_name="Agent", title="Steps per Episode", height=400):
    """Create a steps-per-episode chart."""
    if not history:
        return _empty_figure(title, height)
    
    episodes = list(range(1, len(history) + 1))
    steps = [ep['steps'] for ep in history]
    window = max(5, len(history) // 10)
    ma = _moving_average(steps, window)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=episodes, y=steps,
        mode='lines', name='Raw Steps',
        line=dict(color=COLORS['accent'], width=1),
        opacity=0.3,
    ))
    
    fig.add_trace(go.Scatter(
        x=episodes, y=ma,
        mode='lines', name=f'Moving Avg ({window})',
        line=dict(color=COLORS['accent'], width=3),
    ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(title="Episode", gridcolor=COLORS['grid_line']),
        yaxis=dict(title="Steps", gridcolor=COLORS['grid_line']),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    
    return fig


def create_success_rate_chart(history, title="Success Rate", height=400):
    """Create a rolling success rate chart."""
    if not history:
        return _empty_figure(title, height)
    
    episodes = list(range(1, len(history) + 1))
    successes = [1.0 if ep['success'] else 0.0 for ep in history]
    window = max(10, len(history) // 8)
    rates = _moving_average(successes, window)
    rates = [r * 100 for r in rates]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=episodes, y=rates,
        mode='lines', name='Success Rate',
        line=dict(color=COLORS['success'], width=3),
        fill='tozeroy',
        fillcolor='rgba(0,200,83,0.1)',
    ))
    
    fig.add_hline(y=80, line=dict(color=COLORS['warning'], dash='dash', width=1),
                  annotation_text="80% Threshold", annotation_font_color=COLORS['warning'])
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(title="Episode", gridcolor=COLORS['grid_line']),
        yaxis=dict(title="Success Rate (%)", range=[0, 105], gridcolor=COLORS['grid_line']),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    
    return fig


def create_epsilon_decay_chart(history, title="Exploration Rate (ε) Decay", height=350):
    """Show epsilon decay over episodes."""
    if not history:
        return _empty_figure(title, height)
    
    episodes = list(range(1, len(history) + 1))
    epsilons = [ep['epsilon'] for ep in history]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=episodes, y=epsilons,
        mode='lines', name='Epsilon',
        line=dict(color=COLORS['warning'], width=2.5),
        fill='tozeroy',
        fillcolor='rgba(255,214,0,0.1)',
    ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(title="Episode", gridcolor=COLORS['grid_line']),
        yaxis=dict(title="Epsilon (ε)", range=[0, 1.05], gridcolor=COLORS['grid_line']),
        showlegend=False,
    )
    
    return fig


def create_td_error_chart(history, title="TD Error Convergence", height=400):
    """Show average TD error convergence over episodes."""
    if not history:
        return _empty_figure(title, height)
    
    episodes = list(range(1, len(history) + 1))
    errors = [ep['avg_td_error'] for ep in history]
    window = max(5, len(history) // 10)
    ma = _moving_average(errors, window)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=episodes, y=errors,
        mode='lines', name='Raw TD Error',
        line=dict(color=COLORS['error'], width=1),
        opacity=0.3,
    ))
    
    fig.add_trace(go.Scatter(
        x=episodes, y=ma,
        mode='lines', name=f'Moving Avg ({window})',
        line=dict(color=COLORS['error'], width=3),
    ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(title="Episode", gridcolor=COLORS['grid_line']),
        yaxis=dict(title="Avg TD Error", gridcolor=COLORS['grid_line']),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
    )
    
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPARISON CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def create_comparison_chart(q_history, sarsa_history, metric='total_reward',
                            title="Q-Learning vs SARSA", ylabel="Value", height=450):
    """
    Side-by-side comparison of Q-Learning and SARSA for a given metric.
    """
    if not q_history or not sarsa_history:
        return _empty_figure(title, height)
    
    fig = go.Figure()
    window = max(5, max(len(q_history), len(sarsa_history)) // 10)
    
    for history, name, color in [
        (q_history, "Q-Learning", COLORS['primary']),
        (sarsa_history, "SARSA", COLORS['secondary']),
    ]:
        episodes = list(range(1, len(history) + 1))
        values = [ep[metric] for ep in history]
        ma = _moving_average(values, window)
        
        fig.add_trace(go.Scatter(
            x=episodes, y=values,
            mode='lines', name=f'{name} (raw)',
            line=dict(color=color, width=1),
            opacity=0.2,
            showlegend=False,
        ))
        
        fig.add_trace(go.Scatter(
            x=episodes, y=ma,
            mode='lines', name=name,
            line=dict(color=color, width=3),
        ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(title="Episode", gridcolor=COLORS['grid_line']),
        yaxis=dict(title=ylabel, gridcolor=COLORS['grid_line']),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=14)),
    )
    
    return fig


def create_path_overlay(env, q_agent=None, sarsa_agent=None,
                        title="Optimal Paths Comparison", height=550):
    """
    Show both Q-Learning and SARSA learned paths overlaid on the grid.
    """
    n = env.grid_size
    fig = go.Figure()
    
    # Draw grid cells
    grid = env.get_grid()
    for r in range(n):
        for c in range(n):
            cell_type = int(grid[r, c])
            color = CELL_COLORS_MAP.get(cell_type, COLORS['empty'])
            fig.add_shape(
                type="rect",
                x0=c - 0.45, x1=c + 0.45,
                y0=(n - 1 - r) - 0.45, y1=(n - 1 - r) + 0.45,
                fillcolor=color,
                line=dict(color=COLORS['grid_line'], width=1.5),
                layer="below",
            )
    
    # Cell labels
    annotations = []
    for r in range(n):
        for c in range(n):
            cell_type = int(grid[r, c])
            if (r, c) == env.goal:
                label = '🎯'
            elif (r, c) == env.start:
                label = '🏁'
            elif cell_type == 1:
                label = '🧱'
            elif cell_type == 2:
                label = '⚡'
            else:
                label = ''
            if label:
                annotations.append(dict(
                    x=c, y=n - 1 - r,
                    text=label, showarrow=False,
                    font=dict(size=max(12, 24 - n)),
                ))
    
    # Draw paths
    if q_agent is not None:
        q_path = env.get_optimal_path(q_agent)
        if len(q_path) > 1:
            fig.add_trace(go.Scatter(
                x=[c + 0.1 for _, c in q_path],
                y=[n - 1 - r + 0.1 for r, _ in q_path],
                mode='lines+markers',
                line=dict(color=COLORS['primary'], width=4),
                marker=dict(size=8, symbol='circle', color=COLORS['primary']),
                name='Q-Learning Path',
                hovertext=[f"Step {i}" for i in range(len(q_path))],
            ))
    
    if sarsa_agent is not None:
        sarsa_path = env.get_optimal_path(sarsa_agent)
        if len(sarsa_path) > 1:
            fig.add_trace(go.Scatter(
                x=[c - 0.1 for _, c in sarsa_path],
                y=[n - 1 - r - 0.1 for r, _ in sarsa_path],
                mode='lines+markers',
                line=dict(color=COLORS['secondary'], width=4, dash='dash'),
                marker=dict(size=8, symbol='diamond', color=COLORS['secondary']),
                name='SARSA Path',
                hovertext=[f"Step {i}" for i in range(len(sarsa_path))],
            ))
    
    # BFS optimal path
    bfs_path = env._bfs_path()
    if len(bfs_path) > 1:
        fig.add_trace(go.Scatter(
            x=[c for _, c in bfs_path],
            y=[n - 1 - r for r, _ in bfs_path],
            mode='lines',
            line=dict(color='rgba(255,255,255,0.15)', width=8),
            name='BFS Optimal',
        ))
    
    fig.update_layout(
        **_base_layout(title, height),
        xaxis=dict(
            range=[-0.6, n - 0.4], showgrid=False, zeroline=False,
            tickmode='array', tickvals=list(range(n)), title="Column",
            constrain='domain',
        ),
        yaxis=dict(
            range=[-0.6, n - 0.4], showgrid=False, zeroline=False,
            tickmode='array', tickvals=list(range(n)),
            ticktext=[str(n - 1 - i) for i in range(n)],
            title="Row", scaleanchor="x", scaleratio=1,
        ),
        annotations=annotations,
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=14)),
    )
    
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _moving_average(data, window):
    """Compute simple moving average with min_periods=1."""
    if not data:
        return []
    result = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        result.append(np.mean(data[start:i + 1]))
    return result


def _empty_figure(title, height=400):
    """Return an empty figure with a 'no data' message."""
    fig = go.Figure()
    fig.update_layout(
        **_base_layout(title, height),
        annotations=[dict(
            text="Train the model first to see results",
            x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False, font=dict(size=18, color=COLORS['text_dim']),
        )],
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, showticklabels=False),
    )
    return fig
