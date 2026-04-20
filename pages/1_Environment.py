"""
Environment Configuration Page.

Allows users to configure the warehouse grid, set obstacle counts,
preview the environment, and store configuration in session state.
"""

import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from environment import WarehouseEnv
from utils.visualization import create_grid_figure, COLORS

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Environment | Warehouse RL", page_icon="🏭", layout="wide")

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .block-container { padding-top: 1.5rem; max-width: 1200px; }
    
    .page-header {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF6B35, #00D4AA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .page-subtitle {
        color: #8892A0;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .config-card {
        background: linear-gradient(145deg, #1A1F2B, #151B28);
        border: 1px solid #2A3244;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .config-card h4 {
        color: #FAFAFA;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        margin-right: 1.2rem;
        font-size: 0.85rem;
        color: #8892A0;
    }
    .legend-dot {
        width: 14px;
        height: 14px;
        border-radius: 4px;
        display: inline-block;
    }
    .info-box {
        background: rgba(255, 107, 53, 0.08);
        border: 1px solid rgba(255, 107, 53, 0.25);
        border-radius: 12px;
        padding: 1.2rem;
        color: #CCC;
        font-size: 0.9rem;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="page-header">🏭 Warehouse Environment</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Configure the grid-world warehouse layout, obstacles, and display settings</div>', unsafe_allow_html=True)

# ─── Sidebar Controls ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Environment Settings")
    st.markdown("---")
    
    grid_size = st.slider("Grid Size", min_value=4, max_value=15, value=8, step=1,
                          help="Size of the square grid (N×N)")
    
    max_obstacles = (grid_size * grid_size) // 3 - 2
    
    num_static = st.slider("Static Obstacles 🧱", min_value=0, max_value=max_obstacles,
                           value=min(6, max_obstacles), step=1,
                           help="Permanent obstacles (shelves, walls)")
    
    remaining = max(0, max_obstacles - num_static)
    num_dynamic = st.slider("Dynamic Obstacles ⚡", min_value=0, max_value=remaining,
                            value=min(3, remaining), step=1,
                            help="Obstacles that move between episodes")
    
    st.markdown("---")
    st.markdown("#### 📍 Positions")
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        start_row = st.number_input("Start Row", 0, grid_size - 1, 0)
    with col_s2:
        start_col = st.number_input("Start Col", 0, grid_size - 1, 0)
    
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        goal_row = st.number_input("Goal Row", 0, grid_size - 1, grid_size - 1)
    with col_g2:
        goal_col = st.number_input("Goal Col", 0, grid_size - 1, grid_size - 1)
    
    st.markdown("---")
    dynamic_mode = st.toggle("Enable Dynamic Obstacles", value=True,
                             help="Dynamic obstacles relocate every 5 episodes")
    
    seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42,
                           help="Set seed for reproducible layouts")

# ─── Build Environment ───────────────────────────────────────────────────────
start = (int(start_row), int(start_col))
goal = (int(goal_row), int(goal_col))

if start == goal:
    st.error("⚠️ Start and Goal positions must be different!")
    st.stop()

env = WarehouseEnv(
    grid_size=grid_size,
    num_static=num_static,
    num_dynamic=num_dynamic,
    start=start,
    goal=goal,
    dynamic_mode=dynamic_mode,
    seed=int(seed),
)

# Store in session state
st.session_state['env_config'] = {
    'grid_size': grid_size,
    'num_static': num_static,
    'num_dynamic': num_dynamic,
    'start': start,
    'goal': goal,
    'dynamic_mode': dynamic_mode,
    'seed': int(seed),
}
st.session_state['env'] = env

# ─── Main Content ────────────────────────────────────────────────────────────
col_grid, col_info = st.columns([3, 2])

with col_grid:
    st.markdown("### 🗺️ Grid Preview")
    
    # Legend
    st.markdown(f"""
    <div style="margin-bottom:0.8rem;">
        <span class="legend-item"><span class="legend-dot" style="background:{COLORS['start']};"></span> Start 🏁</span>
        <span class="legend-item"><span class="legend-dot" style="background:{COLORS['goal']};"></span> Goal 🎯</span>
        <span class="legend-item"><span class="legend-dot" style="background:{COLORS['static_obs']};"></span> Static 🧱</span>
        <span class="legend-item"><span class="legend-dot" style="background:{COLORS['dynamic_obs']};"></span> Dynamic ⚡</span>
        <span class="legend-item"><span class="legend-dot" style="background:{COLORS['empty']};"></span> Empty</span>
    </div>
    """, unsafe_allow_html=True)
    
    fig = create_grid_figure(env, title="", height=500)
    st.plotly_chart(fig, use_container_width=True)

with col_info:
    st.markdown("### 📊 Environment Stats")
    
    # Metrics
    m1, m2 = st.columns(2)
    m1.metric("Grid Size", f"{grid_size}×{grid_size}")
    m2.metric("Total Cells", grid_size * grid_size)
    
    m3, m4 = st.columns(2)
    m3.metric("Static Obstacles", len(env.static_obstacles))
    m4.metric("Dynamic Obstacles", len(env.dynamic_obstacles))
    
    m5, m6 = st.columns(2)
    free_cells = grid_size * grid_size - len(env.static_obstacles) - len(env.dynamic_obstacles) - 2
    m5.metric("Free Cells", free_cells)
    
    bfs_path = env._bfs_path()
    m6.metric("BFS Shortest Path", f"{len(bfs_path) - 1} steps")
    
    st.markdown("---")
    
    # Config summary
    st.markdown("### ⚙️ Configuration")
    st.markdown(f"""
    <div class="config-card">
        <table style="width:100%; color:#CCC; font-size:0.88rem;">
            <tr><td style="color:#8892A0;">Start Position</td><td><strong>({start[0]}, {start[1]})</strong></td></tr>
            <tr><td style="color:#8892A0;">Goal Position</td><td><strong>({goal[0]}, {goal[1]})</strong></td></tr>
            <tr><td style="color:#8892A0;">Dynamic Mode</td><td><strong>{'✅ Enabled' if dynamic_mode else '❌ Disabled'}</strong></td></tr>
            <tr><td style="color:#8892A0;">Max Steps/Episode</td><td><strong>{env.max_steps}</strong></td></tr>
            <tr><td style="color:#8892A0;">Random Seed</td><td><strong>{seed}</strong></td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)
    
    # Regenerate button
    if st.button("🔄 Regenerate Layout", use_container_width=True):
        import random as rnd
        new_seed = rnd.randint(0, 9999)
        st.session_state['env_config']['seed'] = new_seed
        st.rerun()

# ─── Reward Structure ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 💰 Reward Structure")

r1, r2, r3, r4 = st.columns(4)

with r1:
    st.markdown("""
    <div class="config-card" style="text-align:center;">
        <div style="font-size:2rem; color:#00C853; font-weight:800;">+100</div>
        <div style="color:#8892A0; font-size:0.85rem;">Reaching Goal 🎯</div>
    </div>
    """, unsafe_allow_html=True)

with r2:
    st.markdown("""
    <div class="config-card" style="text-align:center;">
        <div style="font-size:2rem; color:#FF1744; font-weight:800;">−10</div>
        <div style="color:#8892A0; font-size:0.85rem;">Hitting Obstacle 🧱</div>
    </div>
    """, unsafe_allow_html=True)

with r3:
    st.markdown("""
    <div class="config-card" style="text-align:center;">
        <div style="font-size:2rem; color:#FFD600; font-weight:800;">−5</div>
        <div style="color:#8892A0; font-size:0.85rem;">Hitting Wall 🚧</div>
    </div>
    """, unsafe_allow_html=True)

with r4:
    st.markdown("""
    <div class="config-card" style="text-align:center;">
        <div style="font-size:2rem; color:#7B68EE; font-weight:800;">−0.5 / −1</div>
        <div style="color:#8892A0; font-size:0.85rem;">Step (closer / farther)</div>
    </div>
    """, unsafe_allow_html=True)

# ─── Info Box ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="info-box" style="margin-top:1rem;">
    <strong style="color:#FF6B35;">💡 How it works:</strong> The environment validates that a path from start to goal 
    always exists using BFS. Dynamic obstacles relocate every 5 episodes when enabled, forcing the agent to 
    adapt its strategy. The reward function encourages the agent to reach the goal quickly while penalizing 
    wall/obstacle collisions and unnecessary steps.
</div>
""", unsafe_allow_html=True)
