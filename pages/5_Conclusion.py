"""
Conclusion Page.

Summarizes findings, limitations, and future improvements.
Provides a final summary suitable for a presentation.
"""

import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.metrics import TrainingMetrics

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Conclusion | Warehouse RL", page_icon="🎯", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .block-container { padding-top: 1.5rem; max-width: 1100px; }
    
    .page-header {
        font-size: 2rem; font-weight: 800;
        background: linear-gradient(135deg, #FF6B35, #00D4AA);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .page-subtitle { color: #8892A0; font-size: 1rem; margin-bottom: 1.8rem; }
    
    .conclusion-card {
        background: linear-gradient(145deg, #1A1F2B, #151B28);
        border: 1px solid #2A3244; border-radius: 16px;
        padding: 2rem; margin-bottom: 1.5rem;
    }
    .conclusion-card h3 {
        color: #FAFAFA; font-weight: 700; margin-bottom: 1rem;
        font-size: 1.2rem;
    }
    .conclusion-card p, .conclusion-card li {
        color: #B0B8C4; font-size: 0.93rem; line-height: 1.75;
    }
    .conclusion-card strong { color: #FAFAFA; }
    
    .finding-item {
        display: flex; align-items: flex-start; gap: 1rem;
        padding: 0.8rem 0; border-bottom: 1px solid #1E2536;
    }
    .finding-item:last-child { border-bottom: none; }
    .finding-icon { font-size: 1.5rem; min-width: 2rem; text-align: center; }
    .finding-text { color: #B0B8C4; font-size: 0.93rem; line-height: 1.65; }
    .finding-text strong { color: #FAFAFA; }
    
    .highlight-orange { color: #FF6B35; font-weight: 600; }
    .highlight-teal { color: #00D4AA; font-weight: 600; }
    .highlight-purple { color: #7B68EE; font-weight: 600; }
    
    .summary-hero {
        background: linear-gradient(135deg, #1A1F2B 0%, #0E1117 50%, #1A1520 100%);
        border: 1px solid rgba(255, 107, 53, 0.2);
        border-radius: 20px; padding: 2.5rem;
        margin-bottom: 2rem; text-align: center;
    }
    .summary-hero h2 {
        font-size: 1.5rem; font-weight: 800; color: #FAFAFA;
        margin-bottom: 0.8rem;
    }
    .summary-hero p {
        color: #8892A0; font-size: 1rem; max-width: 700px;
        margin: 0 auto; line-height: 1.7;
    }
    
    .future-grid {
        display: grid; grid-template-columns: 1fr 1fr;
        gap: 1rem; margin-top: 1rem;
    }
    .future-item {
        background: rgba(123,104,238,0.06);
        border: 1px solid rgba(123,104,238,0.15);
        border-radius: 12px; padding: 1.2rem;
    }
    .future-item h4 {
        color: #FAFAFA; font-size: 0.95rem; margin-bottom: 0.4rem;
    }
    .future-item p {
        color: #8892A0; font-size: 0.85rem; line-height: 1.5; margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="page-header">🎯 Conclusion</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Summary of findings, limitations, and future directions</div>', unsafe_allow_html=True)

# ─── Dynamic Summary Based on Training ──────────────────────────────────────
has_q = 'q_history' in st.session_state and st.session_state['q_history']
has_sarsa = 'sarsa_history' in st.session_state and st.session_state['sarsa_history']

if has_q and has_sarsa:
    q_summary = TrainingMetrics.compute_summary(st.session_state['q_history'], "Q-Learning")
    s_summary = TrainingMetrics.compute_summary(st.session_state['sarsa_history'], "SARSA")
    
    better_reward = "Q-Learning" if q_summary['final_reward'] > s_summary['final_reward'] else "SARSA"
    better_success = "Q-Learning" if q_summary['final_success_rate'] > s_summary['final_success_rate'] else "SARSA"
    better_steps = "Q-Learning" if q_summary['final_steps'] < s_summary['final_steps'] else "SARSA"
    
    st.markdown(f"""
    <div class="summary-hero">
        <h2>📊 Training Results Summary</h2>
        <p>
            Based on your training run, <span class="highlight-orange">{better_reward}</span> achieved 
            higher final rewards, <span class="highlight-teal">{better_success}</span> had a better 
            success rate, and <span class="highlight-purple">{better_steps}</span> found shorter paths.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Dynamic results metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🔶 Q-Learning Reward", f"{q_summary['final_reward']:.1f}")
    m2.metric("🟢 SARSA Reward", f"{s_summary['final_reward']:.1f}")
    m3.metric("🔶 Q-Learning Success", f"{q_summary['final_success_rate']:.1f}%")
    m4.metric("🟢 SARSA Success", f"{s_summary['final_success_rate']:.1f}%")
else:
    st.markdown("""
    <div class="summary-hero">
        <h2>📊 Project Summary</h2>
        <p>
            Train both Q-Learning and SARSA agents on the Training page to see 
            personalized conclusion metrics here. Below are the general findings 
            and conclusions of this project.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  KEY FINDINGS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="conclusion-card">
    <h3>🔍 Key Findings</h3>
    
    <div class="finding-item">
        <div class="finding-icon">📈</div>
        <div class="finding-text">
            <strong>Both algorithms successfully learn navigation.</strong>
            Given sufficient episodes and appropriate hyperparameters, both Q-Learning and 
            SARSA can learn effective policies to navigate the warehouse grid from start to goal.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">⚡</div>
        <div class="finding-text">
            <strong>Q-Learning typically converges faster.</strong>
            As an off-policy method, Q-Learning directly learns the optimal Q-values 
            without being affected by the exploration policy. This often leads to faster 
            convergence, especially in environments with clear optimal paths.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">🛡️</div>
        <div class="finding-text">
            <strong>SARSA learns safer paths.</strong>
            Because SARSA is on-policy and accounts for the exploration behavior during learning, 
            it tends to find paths that maintain a safety margin from obstacles. This is the 
            classic "cliff-walking" effect.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">🔄</div>
        <div class="finding-text">
            <strong>Dynamic obstacles increase the challenge.</strong>
            When obstacles move between episodes, both agents must generalize their learned 
            policies. Q-Learning's aggressive optimization can sometimes struggle more in 
            highly dynamic environments compared to SARSA's conservative approach.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">🎛️</div>
        <div class="finding-text">
            <strong>Hyperparameters significantly impact performance.</strong>
            The learning rate (α), discount factor (γ), and epsilon decay rate all 
            critically affect convergence speed, stability, and final performance. 
            Careful tuning is essential for both algorithms.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">📊</div>
        <div class="finding-text">
            <strong>Visualization aids understanding.</strong>
            The Q-value heatmaps clearly show how the agent values different positions. 
            The policy grid reveals the learned navigation strategy, and the reward curves 
            demonstrate the learning progress over time.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  WHEN TO USE WHICH
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="conclusion-card">
    <h3>🤔 When to Use Which Algorithm?</h3>
    
    <div class="finding-item">
        <div class="finding-icon">🔶</div>
        <div class="finding-text">
            <strong>Use Q-Learning when:</strong>
            <ul>
                <li>You want the theoretically optimal policy</li>
                <li>The environment is relatively stable</li>
                <li>Faster convergence is prioritized</li>
                <li>Risk-taking is acceptable (e.g., no physical consequences)</li>
                <li>You can afford aggressive exploration during training</li>
            </ul>
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">🟢</div>
        <div class="finding-text">
            <strong>Use SARSA when:</strong>
            <ul>
                <li>Safety during learning matters (e.g., real robots)</li>
                <li>The environment has dangerous states near optimal paths</li>
                <li>The policy used during training will also be deployed</li>
                <li>A more conservative, stable learning process is preferred</li>
                <li>The environment is highly dynamic and unpredictable</li>
            </ul>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  LIMITATIONS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="conclusion-card">
    <h3>⚠️ Limitations</h3>
    
    <div class="finding-item">
        <div class="finding-icon">📏</div>
        <div class="finding-text">
            <strong>Scalability:</strong> Q-table approaches don't scale well to very large 
            state spaces. For grids larger than ~20×20, the Q-table becomes enormous and 
            learning slows dramatically. Deep RL (e.g., DQN) would be needed.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">🔢</div>
        <div class="finding-text">
            <strong>Discrete States Only:</strong> The tabular approach requires discrete states. 
            Continuous state spaces (e.g., real robot positions) would require function 
            approximation methods.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">🤖</div>
        <div class="finding-text">
            <strong>Single Agent:</strong> This project considers only a single robot. 
            Real warehouses often have multiple robots requiring multi-agent RL and 
            collision avoidance between agents.
        </div>
    </div>
    
    <div class="finding-item">
        <div class="finding-icon">🧊</div>
        <div class="finding-text">
            <strong>Simplified Physics:</strong> The grid world uses discrete movements 
            without momentum, turning radius, or energy constraints that real robots face.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  FUTURE WORK
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="conclusion-card">
    <h3>🚀 Future Improvements</h3>
    <div class="future-grid">
        <div class="future-item">
            <h4>🧠 Deep Q-Network (DQN)</h4>
            <p>Replace Q-tables with neural networks for function approximation, enabling learning in much larger state spaces.</p>
        </div>
        <div class="future-item">
            <h4>👥 Multi-Agent RL</h4>
            <p>Extend to multiple robots that must coordinate navigation and avoid collisions with each other.</p>
        </div>
        <div class="future-item">
            <h4>📡 Continuous State Spaces</h4>
            <p>Use continuous coordinates instead of grid cells, with physics-based movement and more realistic dynamics.</p>
        </div>
        <div class="future-item">
            <h4>🏗️ Complex Environments</h4>
            <p>Add multi-floor navigation, elevators, conveyor belts, one-way paths, and time-varying reward zones.</p>
        </div>
        <div class="future-item">
            <h4>🔬 Advanced Algorithms</h4>
            <p>Implement PPO, A3C, or SAC for more efficient learning and better handling of complex environments.</p>
        </div>
        <div class="future-item">
            <h4>📱 Real Robot Integration</h4>
            <p>Transfer the learned policy to a physical robot using sim-to-real techniques and ROS integration.</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  PRESENTATION GUIDE
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="conclusion-card">
    <h3>🎤 Suggested Presentation Flow</h3>
    <p>When presenting this project, follow this order for maximum impact:</p>
    <br>
    <ol style="color:#B0B8C4; line-height:2.2;">
        <li><strong style="color:#FAFAFA;">Problem Introduction</strong> — Explain the warehouse navigation challenge and why static planning fails</li>
        <li><strong style="color:#FAFAFA;">RL Introduction</strong> — Brief overview of reinforcement learning concepts (agent, environment, reward)</li>
        <li><strong style="color:#FAFAFA;">Environment Demo</strong> — Show the grid configuration page, explain obstacles and reward structure</li>
        <li><strong style="color:#FAFAFA;">Algorithm Explanation</strong> — Describe Q-Learning vs SARSA update rules and their key difference</li>
        <li><strong style="color:#FAFAFA;">Live Training</strong> — Run training on both algorithms in front of the audience</li>
        <li><strong style="color:#FAFAFA;">Results Analysis</strong> — Walk through reward curves, heatmaps, and policy visualizations</li>
        <li><strong style="color:#FAFAFA;">Comparison</strong> — Show the comparison table and explain which algorithm did better and why</li>
        <li><strong style="color:#FAFAFA;">Agent Simulation</strong> — Play the animation of the trained agent navigating the warehouse</li>
        <li><strong style="color:#FAFAFA;">Conclusion</strong> — Summarize findings, discuss limitations and future work</li>
        <li><strong style="color:#FAFAFA;">Q&A</strong> — Address questions using the interactive dashboard for live demonstrations</li>
    </ol>
</div>
""", unsafe_allow_html=True)

# ─── Final Statement ────────────────────────────────────────────────────────
st.markdown("""
<div class="summary-hero" style="margin-top:2rem;">
    <h2>✅ Project Conclusion</h2>
    <p>
        This project successfully demonstrates that reinforcement learning agents can 
        learn to navigate dynamic warehouse environments. Both Q-Learning and SARSA 
        prove effective, with Q-Learning generally converging faster and SARSA learning 
        safer policies. The interactive dashboard makes the learning process visible 
        and understandable, serving as both a research tool and a presentation platform.
    </p>
</div>
""", unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#5A6270; font-size:0.8rem; margin-top:3rem;
            padding:1.5rem 0; border-top:1px solid #2A3244;">
    Dynamic Warehouse Robot Navigation using Q-Learning & SARSA ·
    Reinforcement Learning Project · Built with ❤️ using Python, Streamlit & Plotly
</div>
""", unsafe_allow_html=True)
