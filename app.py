"""
Dynamic Warehouse Robot Navigation using Q-Learning and SARSA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A reinforcement learning-based autonomous path planning system
for dynamic grid environments.

Main Streamlit application — Home page.
"""

import streamlit as st

# ─── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Warehouse RL Navigator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global ─────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    
    .block-container {
        padding-top: 1.5rem;
        max-width: 1200px;
    }
    
    /* ── Hero Section ───────────────────────────────────────── */
    .hero-container {
        background: linear-gradient(135deg, #1A1F2B 0%, #0E1117 50%, #1A1520 100%);
        border: 1px solid rgba(255, 107, 53, 0.2);
        border-radius: 20px;
        padding: 3rem 2.5rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(255,107,53,0.06) 0%, transparent 50%),
                    radial-gradient(circle at 70% 80%, rgba(0,212,170,0.04) 0%, transparent 50%);
        pointer-events: none;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF6B35, #FF8F65, #00D4AA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: #8892A0;
        font-weight: 400;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 107, 53, 0.15);
        color: #FF6B35;
        padding: 0.3rem 0.9rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(255, 107, 53, 0.3);
    }
    .hero-badge.teal {
        background: rgba(0, 212, 170, 0.12);
        color: #00D4AA;
        border-color: rgba(0, 212, 170, 0.3);
    }
    .hero-badge.purple {
        background: rgba(123, 104, 238, 0.12);
        color: #7B68EE;
        border-color: rgba(123, 104, 238, 0.3);
    }
    
    /* ── Info Cards ──────────────────────────────────────────── */
    .info-card {
        background: linear-gradient(145deg, #1A1F2B, #151B28);
        border: 1px solid #2A3244;
        border-radius: 16px;
        padding: 1.8rem;
        margin-bottom: 1rem;
        transition: border-color 0.3s, transform 0.2s;
    }
    .info-card:hover {
        border-color: rgba(255, 107, 53, 0.4);
        transform: translateY(-2px);
    }
    .info-card h3 {
        font-size: 1.1rem;
        font-weight: 700;
        color: #FAFAFA;
        margin-bottom: 0.6rem;
    }
    .info-card p {
        font-size: 0.92rem;
        color: #8892A0;
        line-height: 1.65;
        margin: 0;
    }
    .card-icon {
        font-size: 1.8rem;
        margin-bottom: 0.7rem;
    }
    
    /* ── Section Headers ────────────────────────────────────── */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #FAFAFA;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(255, 107, 53, 0.3);
    }
    
    /* ── Metric Cards ───────────────────────────────────────── */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        flex: 1;
        background: linear-gradient(145deg, #1A1F2B, #15192A);
        border: 1px solid #2A3244;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 800;
        color: #FF6B35;
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #8892A0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* ── Sidebar ────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1117, #151B28);
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }
    
    /* ── Footer ─────────────────────────────────────────────── */
    .footer {
        text-align: center;
        color: #5A6270;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding: 1.5rem 0;
        border-top: 1px solid #2A3244;
    }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🤖 Navigation")
    st.markdown("Use the pages above to explore the project.")
    st.markdown("---")
    st.markdown("""
    **Quick Guide:**
    1. 🏭 **Environment** — Configure the grid
    2. 🎮 **Training** — Train RL agents
    3. 📊 **Results** — View charts & compare
    4. 📖 **About** — Learn the algorithms
    5. 🎯 **Conclusion** — Summary & insights
    """)
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#5A6270; font-size:0.75rem;'>
        Built with Streamlit + Plotly<br>
        Reinforcement Learning Project
    </div>
    """, unsafe_allow_html=True)

# ─── Hero Section ────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Dynamic Warehouse Robot Navigation</div>
    <div class="hero-title" style="font-size: 1.4rem; margin-bottom: 1rem;">
        using Q-Learning &amp; SARSA
    </div>
    <div class="hero-subtitle">
        A reinforcement learning-based autonomous path planning system for dynamic grid environments.
        This interactive dashboard demonstrates how RL agents learn to navigate a warehouse,
        avoid obstacles, and find optimal paths — comparing off-policy Q-Learning with on-policy SARSA.
    </div>
    <span class="hero-badge">🧠 Reinforcement Learning</span>
    <span class="hero-badge teal">🤖 Autonomous Navigation</span>
    <span class="hero-badge purple">📊 Interactive Dashboard</span>
    <span class="hero-badge">⚡ Dynamic Environment</span>
    <span class="hero-badge teal">🔄 Real-time Training</span>
</div>
""", unsafe_allow_html=True)

# ─── Problem Statement ──────────────────────────────────────────────────────
st.markdown('<div class="section-header">📋 Problem Statement</div>', unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    <p>
        Logistics and warehouse automation systems require robots that can navigate efficiently 
        in environments where <strong style="color:#FF6B35;">obstacles may appear, disappear, or move over time</strong>. 
        Traditional static path planning algorithms (like A* or Dijkstra's) compute a fixed path 
        and cannot adapt when the environment changes.
    </p>
    <br>
    <p>
        <strong style="color:#00D4AA;">Reinforcement Learning (RL)</strong> offers a solution: the robot can 
        <em>learn through experience</em>, continuously updating its navigation strategy based on rewards 
        and penalties. This project implements and compares two fundamental RL approaches — 
        <strong style="color:#FF6B35;">Q-Learning</strong> (off-policy) and <strong style="color:#00D4AA;">SARSA</strong> (on-policy) — 
        in a dynamic grid-world warehouse environment.
    </p>
</div>
""", unsafe_allow_html=True)

# ─── Objectives ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🎯 Project Objectives</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">🗺️</div>
        <h3>Dynamic Environment</h3>
        <p>Build a configurable grid-world warehouse with static shelves, 
        dynamic obstacles that move between episodes, and customizable layouts.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">📈</div>
        <h3>Performance Comparison</h3>
        <p>Compare Q-Learning and SARSA across convergence speed, 
        total reward, success rate, path efficiency, and learning stability.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">🧠</div>
        <h3>RL Agent Training</h3>
        <p>Implement Q-Learning (off-policy) and SARSA (on-policy) with 
        epsilon-greedy exploration, configurable hyperparameters, and epsilon decay.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">🖥️</div>
        <h3>Interactive Visualization</h3>
        <p>Present results through an interactive web dashboard with live 
        simulations, heatmaps, reward curves, and policy visualizations.</p>
    </div>
    """, unsafe_allow_html=True)

# ─── Key Features ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">✨ Key Features</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card" style="text-align:center;">
        <div class="card-icon">🏭</div>
        <h3>Custom Warehouse Env</h3>
        <p>Configurable grid size, obstacle density, static/dynamic obstacles, and reward shaping.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card" style="text-align:center;">
        <div class="card-icon">🎮</div>
        <h3>Live Training Controls</h3>
        <p>Adjust alpha, gamma, epsilon, episodes — train and watch agents learn in real time.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card" style="text-align:center;">
        <div class="card-icon">📊</div>
        <h3>Rich Analytics</h3>
        <p>Interactive Plotly charts: reward curves, Q-value heatmaps, policy grids, and path overlays.</p>
    </div>
    """, unsafe_allow_html=True)

# ─── Tech Stack ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🛠️ Technology Stack</div>', unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    <div style="display:flex; flex-wrap:wrap; gap:0.6rem; justify-content:center;">
        <span class="hero-badge">🐍 Python</span>
        <span class="hero-badge teal">🌐 Streamlit</span>
        <span class="hero-badge purple">📊 Plotly</span>
        <span class="hero-badge">🔢 NumPy</span>
        <span class="hero-badge teal">🐼 Pandas</span>
        <span class="hero-badge purple">📉 Matplotlib</span>
        <span class="hero-badge">🧠 Q-Learning</span>
        <span class="hero-badge teal">🔄 SARSA</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── How to Use ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🚀 How to Use This Dashboard</div>', unsafe_allow_html=True)

steps = [
    ("1️⃣", "Environment Setup", "Navigate to the **Environment** page to configure your warehouse grid — set the grid size, number of obstacles, and toggle dynamic obstacle mode."),
    ("2️⃣", "Train the Agents", "Go to the **Training** page, select an algorithm (Q-Learning or SARSA), tune hyperparameters, and click **Start Training** to watch the agent learn."),
    ("3️⃣", "Analyze Results", "Visit the **Results** page to see reward curves, Q-value heatmaps, learned policies, and side-by-side algorithm comparisons."),
    ("4️⃣", "Understand the Theory", "Check the **About** page for detailed explanations of the algorithms, update rules, and how the environment works."),
]

for icon, title, desc in steps:
    st.markdown(f"""
    <div class="info-card" style="display:flex; align-items:flex-start; gap:1rem;">
        <div style="font-size:2rem; min-width:2.5rem;">{icon}</div>
        <div>
            <h3 style="margin:0 0 0.3rem 0;">{title}</h3>
            <p>{desc}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Real-World Relevance ───────────────────────────────────────────────────
st.markdown('<div class="section-header">🌍 Real-World Relevance</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">🏬</div>
        <h3>Amazon Warehouses</h3>
        <p>Amazon uses over 750,000 robots (like Kiva/Proteus) in fulfillment centers. 
        RL helps coordinate multi-robot navigation in dynamic layouts.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">🏥</div>
        <h3>Hospital Logistics</h3>
        <p>Autonomous robots deliver medicines and supplies through 
        hospital corridors with moving people and changing blockers.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">🏭</div>
        <h3>Smart Manufacturing</h3>
        <p>AGVs (Automated Guided Vehicles) on factory floors must 
        adapt routes as production lines and inventory change daily.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-card">
        <div class="card-icon">🚚</div>
        <h3>Last-Mile Delivery</h3>
        <p>Delivery robots on sidewalks face pedestrians, construction, 
        and dynamic obstacles — requiring adaptive path planning.</p>
    </div>
    """, unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Dynamic Warehouse Robot Navigation using Q-Learning & SARSA · 
    Reinforcement Learning Project · Built with ❤️ using Python, Streamlit & Plotly
</div>
""", unsafe_allow_html=True)
