"""
Results & Comparison Page.

Displays comprehensive training analytics, Q-value heatmaps, policy
visualizations, and side-by-side Q-Learning vs SARSA comparison.
"""

import streamlit as st
import sys, os
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from environment import WarehouseEnv
from utils.visualization import (
    create_qvalue_heatmap, create_policy_grid, create_reward_curve,
    create_steps_curve, create_success_rate_chart, create_td_error_chart,
    create_comparison_chart, create_path_overlay, create_epsilon_decay_chart,
    COLORS
)
from utils.metrics import TrainingMetrics

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Results | Warehouse RL", page_icon="📊", layout="wide")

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
    .cmp-card {
        background: linear-gradient(145deg, #1A1F2B, #151B28);
        border: 1px solid #2A3244; border-radius: 16px;
        padding: 1.5rem; margin-bottom: 1rem;
    }
    .cmp-card h4 { color: #FAFAFA; margin-bottom: 0.5rem; }
    .winner-badge {
        display: inline-block; padding: 0.2rem 0.7rem; border-radius: 12px;
        font-size: 0.75rem; font-weight: 700;
        background: rgba(0,200,83,0.15); color: #00C853;
        border: 1px solid rgba(0,200,83,0.3);
    }
    .section-divider {
        border: none; border-top: 1px solid #2A3244;
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="page-header">📊 Results & Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Comprehensive training analytics, policy visualization, and algorithm comparison</div>', unsafe_allow_html=True)

# ─── Check for data ─────────────────────────────────────────────────────────
has_q = 'q_history' in st.session_state and st.session_state['q_history']
has_sarsa = 'sarsa_history' in st.session_state and st.session_state['sarsa_history']

if not has_q and not has_sarsa:
    st.warning("⚠️ No training data available. Go to the **Training** page and train at least one agent first!")
    st.stop()

def get_env():
    if 'env_config' in st.session_state:
        cfg = st.session_state['env_config']
        return WarehouseEnv(
            grid_size=cfg['grid_size'], num_static=cfg['num_static'],
            num_dynamic=cfg['num_dynamic'], start=cfg['start'],
            goal=cfg['goal'], dynamic_mode=cfg['dynamic_mode'], seed=cfg['seed'],
        )
    return WarehouseEnv()

env = get_env()

# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 1: COMPARISON OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if has_q and has_sarsa:
    st.markdown("### 🏆 Algorithm Comparison Overview")
    
    q_summary = TrainingMetrics.compute_summary(st.session_state['q_history'], "Q-Learning")
    s_summary = TrainingMetrics.compute_summary(st.session_state['sarsa_history'], "SARSA")
    
    # Comparison metrics
    metrics = [
        ("Final Avg Reward", 'final_reward', True),
        ("Success Rate (%)", 'final_success_rate', True),
        ("Avg Steps to Goal", 'final_steps', False),
        ("Min Steps", 'min_steps', False),
        ("Convergence Episode", 'convergence_episode', False),
        ("Final TD Error", 'final_td_error', False),
    ]
    
    comparison_data = []
    for label, key, higher_better in metrics:
        q_val = q_summary.get(key, 'N/A')
        s_val = s_summary.get(key, 'N/A')
        
        winner = ""
        if q_val is not None and s_val is not None and q_val != 'N/A' and s_val != 'N/A':
            if higher_better:
                winner = "Q-Learning" if q_val > s_val else ("SARSA" if s_val > q_val else "Tie")
            else:
                winner = "Q-Learning" if q_val < s_val else ("SARSA" if s_val < q_val else "Tie")
        
        comparison_data.append({
            'Metric': label,
            'Q-Learning': f"{q_val:.2f}" if isinstance(q_val, float) else str(q_val),
            'SARSA': f"{s_val:.2f}" if isinstance(s_val, float) else str(s_val),
            'Winner': winner,
        })
    
    df_cmp = pd.DataFrame(comparison_data)
    
    # Style the table
    st.dataframe(
        df_cmp,
        use_container_width=True,
        hide_index=True,
        column_config={
            'Metric': st.column_config.TextColumn("📏 Metric", width="medium"),
            'Q-Learning': st.column_config.TextColumn("🔶 Q-Learning", width="small"),
            'SARSA': st.column_config.TextColumn("🟢 SARSA", width="small"),
            'Winner': st.column_config.TextColumn("🏆 Winner", width="small"),
        }
    )
    
    # Winner counts
    q_wins = sum(1 for d in comparison_data if d['Winner'] == 'Q-Learning')
    s_wins = sum(1 for d in comparison_data if d['Winner'] == 'SARSA')
    ties = sum(1 for d in comparison_data if d['Winner'] == 'Tie')
    
    w1, w2, w3 = st.columns(3)
    w1.metric("🔶 Q-Learning Wins", q_wins)
    w2.metric("🟢 SARSA Wins", s_wins)
    w3.metric("🤝 Ties", ties)
    
    if q_wins > s_wins:
        st.success("🏆 **Q-Learning** performed better overall on this configuration!")
    elif s_wins > q_wins:
        st.success("🏆 **SARSA** performed better overall on this configuration!")
    else:
        st.info("🤝 Both algorithms performed equally well!")

# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 2: COMPARISON CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
if has_q and has_sarsa:
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### 📈 Side-by-Side Comparison Charts")
    
    q_hist = st.session_state['q_history']
    s_hist = st.session_state['sarsa_history']
    
    c1, c2 = st.columns(2)
    with c1:
        fig = create_comparison_chart(q_hist, s_hist, 'total_reward',
                                      "Reward: Q-Learning vs SARSA", "Total Reward")
        st.plotly_chart(fig, use_container_width=True, key="cmp_reward")
    with c2:
        fig = create_comparison_chart(q_hist, s_hist, 'steps',
                                      "Steps: Q-Learning vs SARSA", "Steps")
        st.plotly_chart(fig, use_container_width=True, key="cmp_steps")
    
    c3, c4 = st.columns(2)
    with c3:
        # Success rate comparison
        fig = create_comparison_chart(q_hist, s_hist, 'success',
                                      "Success: Q-Learning vs SARSA", "Success (0/1)")
        st.plotly_chart(fig, use_container_width=True, key="cmp_success")
    with c4:
        fig = create_comparison_chart(q_hist, s_hist, 'avg_td_error',
                                      "TD Error: Q-Learning vs SARSA", "Avg TD Error")
        st.plotly_chart(fig, use_container_width=True, key="cmp_td_error")

# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 3: Q-VALUE HEATMAPS & POLICY
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### 🗺️ Q-Value Heatmaps & Learned Policies")

if has_q and has_sarsa:
    tab_hm_q, tab_hm_s = st.tabs(["🔶 Q-Learning", "🟢 SARSA"])
    
    with tab_hm_q:
        q_agent = st.session_state['q_agent']
        c1, c2 = st.columns(2)
        with c1:
            fig = create_qvalue_heatmap(q_agent, env.grid_size, env,
                                        "Q-Learning — Q-Value Heatmap")
            st.plotly_chart(fig, use_container_width=True, key="hm_q_qval")
        with c2:
            fig = create_policy_grid(q_agent, env.grid_size, env,
                                     "Q-Learning — Learned Policy")
            st.plotly_chart(fig, use_container_width=True, key="hm_q_policy")
    
    with tab_hm_s:
        sarsa_agent = st.session_state['sarsa_agent']
        c1, c2 = st.columns(2)
        with c1:
            fig = create_qvalue_heatmap(sarsa_agent, env.grid_size, env,
                                        "SARSA — Q-Value Heatmap")
            st.plotly_chart(fig, use_container_width=True, key="hm_s_qval")
        with c2:
            fig = create_policy_grid(sarsa_agent, env.grid_size, env,
                                     "SARSA — Learned Policy")
            st.plotly_chart(fig, use_container_width=True, key="hm_s_policy")

elif has_q:
    q_agent = st.session_state['q_agent']
    c1, c2 = st.columns(2)
    with c1:
        fig = create_qvalue_heatmap(q_agent, env.grid_size, env, "Q-Learning — Q-Value Heatmap")
        st.plotly_chart(fig, use_container_width=True, key="solo_q_qval")
    with c2:
        fig = create_policy_grid(q_agent, env.grid_size, env, "Q-Learning — Learned Policy")
        st.plotly_chart(fig, use_container_width=True, key="solo_q_policy")

elif has_sarsa:
    sarsa_agent = st.session_state['sarsa_agent']
    c1, c2 = st.columns(2)
    with c1:
        fig = create_qvalue_heatmap(sarsa_agent, env.grid_size, env, "SARSA — Q-Value Heatmap")
        st.plotly_chart(fig, use_container_width=True, key="solo_s_qval")
    with c2:
        fig = create_policy_grid(sarsa_agent, env.grid_size, env, "SARSA — Learned Policy")
        st.plotly_chart(fig, use_container_width=True, key="solo_s_policy")

# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 4: PATH COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### 🛤️ Learned Path Visualization")

q_agent_obj = st.session_state.get('q_agent', None)
sarsa_agent_obj = st.session_state.get('sarsa_agent', None)

fig = create_path_overlay(env, q_agent_obj, sarsa_agent_obj,
                          "Optimal Paths — Q-Learning vs SARSA vs BFS")
st.plotly_chart(fig, use_container_width=True, key="path_overlay")

# Path stats
if q_agent_obj or sarsa_agent_obj:
    pc1, pc2, pc3 = st.columns(3)
    
    bfs_path = env._bfs_path()
    pc1.metric("BFS Shortest Path", f"{len(bfs_path)-1} steps")
    
    if q_agent_obj:
        q_path = env.get_optimal_path(q_agent_obj)
        reached = q_path[-1] == env.goal if q_path else False
        pc2.metric("Q-Learning Path", f"{len(q_path)-1} steps {'✅' if reached else '❌'}")
    
    if sarsa_agent_obj:
        s_path = env.get_optimal_path(sarsa_agent_obj)
        reached = s_path[-1] == env.goal if s_path else False
        pc3.metric("SARSA Path", f"{len(s_path)-1} steps {'✅' if reached else '❌'}")

# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 5: INDIVIDUAL TRAINING CURVES
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### 📉 Detailed Training Curves")

tab_detail_q, tab_detail_s = st.tabs(["🔶 Q-Learning Details", "🟢 SARSA Details"])

with tab_detail_q:
    if has_q:
        h = st.session_state['q_history']
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(create_reward_curve(h, "Q-Learning", "Q-Learning — Episode Rewards"), use_container_width=True, key="det_q_reward")
        with c2:
            st.plotly_chart(create_steps_curve(h, "Q-Learning", "Q-Learning — Steps per Episode"), use_container_width=True, key="det_q_steps")
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(create_success_rate_chart(h, "Q-Learning — Success Rate"), use_container_width=True, key="det_q_success")
        with c4:
            st.plotly_chart(create_td_error_chart(h, "Q-Learning — TD Error Convergence"), use_container_width=True, key="det_q_td")
    else:
        st.info("Q-Learning not trained yet.")

with tab_detail_s:
    if has_sarsa:
        h = st.session_state['sarsa_history']
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(create_reward_curve(h, "SARSA", "SARSA — Episode Rewards"), use_container_width=True, key="det_s_reward")
        with c2:
            st.plotly_chart(create_steps_curve(h, "SARSA", "SARSA — Steps per Episode"), use_container_width=True, key="det_s_steps")
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(create_success_rate_chart(h, "SARSA — Success Rate"), use_container_width=True, key="det_s_success")
        with c4:
            st.plotly_chart(create_td_error_chart(h, "SARSA — TD Error Convergence"), use_container_width=True, key="det_s_td")
    else:
        st.info("SARSA not trained yet.")

# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 6: DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown("### 💾 Export Data")

dl1, dl2 = st.columns(2)

with dl1:
    if has_q:
        df_q = TrainingMetrics.history_to_dataframe(st.session_state['q_history'], "Q-Learning")
        csv_q = df_q.to_csv(index=False)
        st.download_button(
            "📥 Download Q-Learning Results (CSV)",
            csv_q, "q_learning_results.csv", "text/csv",
            use_container_width=True,
        )

with dl2:
    if has_sarsa:
        df_s = TrainingMetrics.history_to_dataframe(st.session_state['sarsa_history'], "SARSA")
        csv_s = df_s.to_csv(index=False)
        st.download_button(
            "📥 Download SARSA Results (CSV)",
            csv_s, "sarsa_results.csv", "text/csv",
            use_container_width=True,
        )

if has_q and has_sarsa:
    df_combined = TrainingMetrics.combine_histories(
        st.session_state['q_history'], st.session_state['sarsa_history']
    )
    csv_both = df_combined.to_csv(index=False)
    st.download_button(
        "📥 Download Combined Results (CSV)",
        csv_both, "combined_results.csv", "text/csv",
        use_container_width=True,
    )
