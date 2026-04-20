"""
Training Page.

Interactive training controls for Q-Learning and SARSA agents.
Users can adjust hyperparameters, start/stop training, and watch
live progress with animated grid and training metrics.
"""

import streamlit as st
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from environment import WarehouseEnv
from algorithms import QLearningAgent, SARSAAgent
from utils.visualization import (
    create_grid_figure, create_reward_curve, create_steps_curve,
    create_success_rate_chart, create_epsilon_decay_chart, COLORS
)
from utils.metrics import TrainingMetrics

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Training | Warehouse RL", page_icon="🎮", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .block-container { padding-top: 1.5rem; max-width: 1200px; }
    
    .page-header {
        font-size: 2rem; font-weight: 800;
        background: linear-gradient(135deg, #FF6B35, #00D4AA);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .page-subtitle { color: #8892A0; font-size: 1rem; margin-bottom: 1.5rem; }
    .training-card {
        background: linear-gradient(145deg, #1A1F2B, #151B28);
        border: 1px solid #2A3244; border-radius: 16px;
        padding: 1.5rem; margin-bottom: 1rem;
    }
    .progress-badge {
        display: inline-block; padding: 0.25rem 0.8rem;
        border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .badge-running {
        background: rgba(0,200,83,0.15); color: #00C853;
        border: 1px solid rgba(0,200,83,0.3);
    }
    .badge-done {
        background: rgba(123,104,238,0.15); color: #7B68EE;
        border: 1px solid rgba(123,104,238,0.3);
    }
    .badge-idle {
        background: rgba(136,146,160,0.15); color: #8892A0;
        border: 1px solid rgba(136,146,160,0.3);
    }
    .algo-tab {
        background: linear-gradient(145deg, #1A1F2B, #151B28);
        border: 1px solid #2A3244; border-radius: 12px;
        padding: 1rem 1.5rem; text-align: center;
    }
    .algo-tab.active {
        border-color: #FF6B35;
        background: linear-gradient(145deg, #1F1A15, #1A1510);
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="page-header">🎮 Training Center</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Train Q-Learning and SARSA agents with real-time progress tracking</div>', unsafe_allow_html=True)

# ─── Initialize Environment ─────────────────────────────────────────────────
def get_env():
    """Get or create the warehouse environment from session state."""
    if 'env_config' in st.session_state:
        cfg = st.session_state['env_config']
        return WarehouseEnv(
            grid_size=cfg['grid_size'],
            num_static=cfg['num_static'],
            num_dynamic=cfg['num_dynamic'],
            start=cfg['start'],
            goal=cfg['goal'],
            dynamic_mode=cfg['dynamic_mode'],
            seed=cfg['seed'],
        )
    return WarehouseEnv()

# ─── Sidebar: Hyperparameters ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧪 Hyperparameters")
    st.markdown("---")
    
    algorithm = st.selectbox(
        "Algorithm",
        ["Q-Learning", "SARSA", "Both (Compare)"],
        index=2,
        help="Select which algorithm(s) to train"
    )
    
    st.markdown("---")
    
    num_episodes = st.slider(
        "Number of Episodes", 100, 5000, 1000, step=100,
        help="Total training episodes"
    )
    
    alpha = st.slider(
        "Learning Rate (α)", 0.01, 1.0, 0.1, step=0.01,
        help="Step size for Q-value updates"
    )
    
    gamma = st.slider(
        "Discount Factor (γ)", 0.0, 1.0, 0.99, step=0.01,
        help="Weight for future rewards"
    )
    
    epsilon_start = st.slider(
        "Initial Epsilon (ε)", 0.0, 1.0, 1.0, step=0.05,
        help="Initial exploration rate"
    )
    
    epsilon_decay = st.slider(
        "Epsilon Decay", 0.9, 0.9999, 0.995, step=0.001, format="%.4f",
        help="Multiplicative decay per episode"
    )
    
    epsilon_min = st.slider(
        "Min Epsilon", 0.0, 0.2, 0.01, step=0.005,
        help="Minimum exploration rate"
    )
    
    st.markdown("---")
    
    animation_speed = st.slider(
        "Simulation Speed", 0.05, 1.0, 0.3, step=0.05,
        help="Delay between animation frames (seconds)"
    )

# ─── Training Functions ─────────────────────────────────────────────────────
def train_agent(agent_class, agent_name, env_base, num_eps, params, progress_bar, status_text, chart_placeholder):
    """Train an agent and return the agent + history."""
    agent = agent_class(
        action_space=4,
        alpha=params['alpha'],
        gamma=params['gamma'],
        epsilon=params['epsilon_start'],
        epsilon_decay=params['epsilon_decay'],
        epsilon_min=params['epsilon_min'],
    )
    
    env = env_base.copy()
    
    for ep in range(num_eps):
        episode_data = agent.train_episode(env)
        
        # Update progress
        progress = (ep + 1) / num_eps
        progress_bar.progress(progress)
        
        success_str = "✅" if episode_data['success'] else "❌"
        status_text.markdown(
            f"**{agent_name}** — Episode **{ep+1}/{num_eps}** | "
            f"Reward: `{episode_data['total_reward']:.1f}` | "
            f"Steps: `{episode_data['steps']}` | "
            f"ε: `{episode_data['epsilon']:.4f}` | "
            f"Result: {success_str}"
        )
        
        # Update chart every 10% or at the end
        if (ep + 1) % max(1, num_eps // 10) == 0 or ep == num_eps - 1:
            fig = create_reward_curve(agent.training_history, agent_name,
                                      title=f"{agent_name} — Training Progress")
            chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"chart_{agent_name}_{ep}")
    
    return agent

# ─── Main Content ────────────────────────────────────────────────────────────
# Training parameters
params = {
    'alpha': alpha,
    'gamma': gamma,
    'epsilon_start': epsilon_start,
    'epsilon_decay': epsilon_decay,
    'epsilon_min': epsilon_min,
}

# Config display
st.markdown("### ⚙️ Training Configuration")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Algorithm", algorithm.split(" ")[0])
c2.metric("Episodes", num_episodes)
c3.metric("α (LR)", f"{alpha}")
c4.metric("γ (Discount)", f"{gamma}")
c5.metric("ε₀ → ε_min", f"{epsilon_start}→{epsilon_min}")

st.markdown("---")

# ─── Training Controls ──────────────────────────────────────────────────────
col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])

with col_btn1:
    train_clicked = st.button("🚀 Start Training", use_container_width=True, type="primary")

with col_btn2:
    reset_clicked = st.button("🔄 Reset All", use_container_width=True)

with col_btn3:
    save_clicked = st.button("💾 Save Results as CSV", use_container_width=True)

if reset_clicked:
    for key in ['q_agent', 'sarsa_agent', 'q_history', 'sarsa_history', 'training_done']:
        if key in st.session_state:
            del st.session_state[key]
    st.success("✅ All training data cleared!")
    st.rerun()

# ─── Execute Training ───────────────────────────────────────────────────────
if train_clicked:
    env_base = get_env()
    
    train_q = algorithm in ["Q-Learning", "Both (Compare)"]
    train_sarsa = algorithm in ["SARSA", "Both (Compare)"]
    
    if train_q:
        st.markdown("---")
        st.markdown("""
        <div class="training-card">
            <h4 style="color:#FF6B35;">🔶 Q-Learning Training</h4>
            <p style="color:#8892A0; font-size:0.85rem;">
                Off-policy TD control — learns optimal Q-values using max Q(s', a')
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        q_progress = st.progress(0)
        q_status = st.empty()
        q_chart = st.empty()
        
        q_agent = train_agent(
            QLearningAgent, "Q-Learning", env_base, num_episodes,
            params, q_progress, q_status, q_chart
        )
        
        st.session_state['q_agent'] = q_agent
        st.session_state['q_history'] = q_agent.training_history
        
        summary = TrainingMetrics.compute_summary(q_agent.training_history, "Q-Learning")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Avg Reward", f"{summary['final_reward']:.1f}")
        m2.metric("Success Rate", f"{summary['final_success_rate']:.1f}%")
        m3.metric("Min Steps", f"{summary['min_steps']}")
        conv = summary['convergence_episode']
        m4.metric("Convergence", f"Ep {conv}" if conv else "N/A")
        
        st.success("✅ Q-Learning training complete!")
    
    if train_sarsa:
        st.markdown("---")
        st.markdown("""
        <div class="training-card">
            <h4 style="color:#00D4AA;">🟢 SARSA Training</h4>
            <p style="color:#8892A0; font-size:0.85rem;">
                On-policy TD control — learns Q-values using the actual next action Q(s', a')
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        s_progress = st.progress(0)
        s_status = st.empty()
        s_chart = st.empty()
        
        sarsa_agent = train_agent(
            SARSAAgent, "SARSA", env_base, num_episodes,
            params, s_progress, s_status, s_chart
        )
        
        st.session_state['sarsa_agent'] = sarsa_agent
        st.session_state['sarsa_history'] = sarsa_agent.training_history
        
        summary = TrainingMetrics.compute_summary(sarsa_agent.training_history, "SARSA")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Avg Reward", f"{summary['final_reward']:.1f}")
        m2.metric("Success Rate", f"{summary['final_success_rate']:.1f}%")
        m3.metric("Min Steps", f"{summary['min_steps']}")
        conv = summary['convergence_episode']
        m4.metric("Convergence", f"Ep {conv}" if conv else "N/A")
        
        st.success("✅ SARSA training complete!")
    
    st.session_state['training_done'] = True

# ─── Save Results ────────────────────────────────────────────────────────────
if save_clicked:
    saved_files = []
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(base_dir, exist_ok=True)
    
    if 'q_history' in st.session_state:
        path = os.path.join(base_dir, 'q_learning_results.csv')
        TrainingMetrics.save_to_csv(st.session_state['q_history'], path, "Q-Learning")
        saved_files.append(path)
    
    if 'sarsa_history' in st.session_state:
        path = os.path.join(base_dir, 'sarsa_results.csv')
        TrainingMetrics.save_to_csv(st.session_state['sarsa_history'], path, "SARSA")
        saved_files.append(path)
    
    if saved_files:
        st.success(f"✅ Results saved to: {', '.join(saved_files)}")
    else:
        st.warning("⚠️ No training data to save. Train first!")

# ─── Live Simulation ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🎬 Agent Simulation")
st.markdown("Watch the trained agent navigate the warehouse using its learned policy.")

sim_col1, sim_col2 = st.columns([1, 1])

with sim_col1:
    sim_algo = st.selectbox("Simulate Agent", ["Q-Learning", "SARSA"], key="sim_algo_select")

with sim_col2:
    simulate_clicked = st.button("▶️ Play Simulation", use_container_width=True)

if simulate_clicked:
    agent_key = 'q_agent' if sim_algo == "Q-Learning" else 'sarsa_agent'
    
    if agent_key not in st.session_state:
        st.warning(f"⚠️ {sim_algo} agent not trained yet. Train it first!")
    else:
        agent = st.session_state[agent_key]
        env_sim = get_env()
        env_sim.reset(move_obstacles=False)
        
        # Get learned path
        path = env_sim.get_optimal_path(agent)
        
        if len(path) <= 1:
            st.warning("⚠️ Agent could not find a path. Try retraining with more episodes.")
        else:
            sim_placeholder = st.empty()
            step_info = st.empty()
            
            color = COLORS['primary'] if sim_algo == "Q-Learning" else COLORS['secondary']
            
            for i, pos in enumerate(path):
                partial_path = path[:i+1]
                fig = create_grid_figure(
                    env_sim, agent_pos=pos, path=partial_path,
                    title=f"{sim_algo} — Step {i}/{len(path)-1}",
                    height=480,
                )
                sim_placeholder.plotly_chart(fig, use_container_width=True, key=f"sim_{i}")
                
                if pos == env_sim.goal:
                    step_info.success(f"🎯 **Goal reached in {i} steps!**")
                else:
                    step_info.info(f"🤖 Position: ({pos[0]}, {pos[1]}) — Step {i}/{len(path)-1}")
                
                time.sleep(animation_speed)
            
            st.balloons()

# ─── Display Previous Training Charts ────────────────────────────────────────
if not train_clicked and ('q_history' in st.session_state or 'sarsa_history' in st.session_state):
    st.markdown("---")
    st.markdown("### 📈 Previous Training Results")
    
    tab_q, tab_s = st.tabs(["🔶 Q-Learning", "🟢 SARSA"])
    
    with tab_q:
        if 'q_history' in st.session_state:
            h = st.session_state['q_history']
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(create_reward_curve(h, "Q-Learning"), use_container_width=True, key="prev_q_reward")
            with c2:
                st.plotly_chart(create_steps_curve(h, "Q-Learning"), use_container_width=True, key="prev_q_steps")
            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(create_success_rate_chart(h), use_container_width=True, key="prev_q_success")
            with c4:
                st.plotly_chart(create_epsilon_decay_chart(h), use_container_width=True, key="prev_q_epsilon")
        else:
            st.info("Q-Learning not trained yet.")
    
    with tab_s:
        if 'sarsa_history' in st.session_state:
            h = st.session_state['sarsa_history']
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(create_reward_curve(h, "SARSA"), use_container_width=True, key="prev_s_reward")
            with c2:
                st.plotly_chart(create_steps_curve(h, "SARSA"), use_container_width=True, key="prev_s_steps")
            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(create_success_rate_chart(h), use_container_width=True, key="prev_s_success")
            with c4:
                st.plotly_chart(create_epsilon_decay_chart(h), use_container_width=True, key="prev_s_epsilon")
        else:
            st.info("SARSA not trained yet.")
