"""
About Page — Algorithm Explanations & Theory.

Detailed explanations of Q-Learning, SARSA, the environment design,
reward structure, and how the system works.
"""

import streamlit as st

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="About | Warehouse RL", page_icon="📖", layout="wide")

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
    
    .theory-card {
        background: linear-gradient(145deg, #1A1F2B, #151B28);
        border: 1px solid #2A3244; border-radius: 16px;
        padding: 2rem; margin-bottom: 1.5rem;
    }
    .theory-card h3 {
        color: #FAFAFA; font-weight: 700; margin-bottom: 1rem;
    }
    .theory-card p, .theory-card li {
        color: #B0B8C4; font-size: 0.93rem; line-height: 1.75;
    }
    .theory-card strong { color: #FAFAFA; }
    
    .formula-box {
        background: rgba(123, 104, 238, 0.08);
        border: 1px solid rgba(123, 104, 238, 0.25);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.1rem;
        color: #E0E0E0;
    }
    
    .highlight-orange { color: #FF6B35; font-weight: 600; }
    .highlight-teal { color: #00D4AA; font-weight: 600; }
    .highlight-purple { color: #7B68EE; font-weight: 600; }
    
    .compare-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1rem 0;
    }
    .compare-table th {
        background: rgba(255,107,53,0.1);
        color: #FF6B35;
        padding: 0.8rem 1rem;
        text-align: left;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        border-bottom: 2px solid #2A3244;
    }
    .compare-table td {
        padding: 0.7rem 1rem;
        color: #B0B8C4;
        font-size: 0.9rem;
        border-bottom: 1px solid #1E2536;
    }
    .compare-table tr:hover td {
        background: rgba(255,255,255,0.02);
    }
    
    .pseudo-code {
        background: #0D1117;
        border: 1px solid #2A3244;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.85rem;
        color: #C9D1D9;
        line-height: 1.7;
        overflow-x: auto;
    }
    .pseudo-keyword { color: #FF7B72; }
    .pseudo-func { color: #D2A8FF; }
    .pseudo-comment { color: #8B949E; font-style: italic; }
    .pseudo-string { color: #A5D6FF; }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="page-header">📖 About the Project</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Understanding the algorithms, environment design, and reinforcement learning concepts</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  REINFORCEMENT LEARNING OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="theory-card">
    <h3>🧠 What is Reinforcement Learning?</h3>
    <p>
        <strong>Reinforcement Learning (RL)</strong> is a type of machine learning where an 
        <span class="highlight-orange">agent</span> learns to make decisions by interacting with an 
        <span class="highlight-teal">environment</span>. Unlike supervised learning, RL doesn't require 
        labeled training data. Instead, the agent learns from <span class="highlight-purple">rewards</span> 
        and <strong>penalties</strong> received after taking actions.
    </p>
    <br>
    <p>The RL loop consists of:</p>
    <ol>
        <li>The agent observes the current <strong>state</strong> (s) of the environment</li>
        <li>The agent selects an <strong>action</strong> (a) based on its policy</li>
        <li>The environment transitions to a new <strong>state</strong> (s') and returns a <strong>reward</strong> (r)</li>
        <li>The agent updates its knowledge using the experience (s, a, r, s')</li>
        <li>This process repeats until the episode ends</li>
    </ol>
    <br>
    <p>
        The goal is to learn a <strong>policy</strong> π(s) → a that maximizes the 
        <strong>cumulative discounted reward</strong> over time.
    </p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  Q-LEARNING
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="theory-card">
    <h3>🔶 Q-Learning (Off-Policy TD Control)</h3>
    <p>
        Q-Learning is an <span class="highlight-orange">off-policy</span> temporal difference (TD) 
        control algorithm. It learns the <strong>optimal action-value function</strong> Q*(s, a) 
        directly, regardless of the policy being followed during exploration.
    </p>
    <br>
    <p><strong>Key characteristic:</strong> Q-Learning updates Q-values using the 
    <span class="highlight-orange">maximum Q-value</span> of the next state — it always assumes the 
    agent will act optimally in the future, even if it's currently exploring randomly.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("**Q-Learning Update Rule:**")
st.latex(r"Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \Big]")

st.markdown("""
<div class="theory-card">
    <h3>📝 Q-Learning Pseudocode</h3>
    <div class="pseudo-code">
        <span class="pseudo-keyword">Initialize</span> Q(s, a) = 0 <span class="pseudo-keyword">for all</span> s, a<br>
        <span class="pseudo-keyword">For each</span> episode:<br>
        &nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-func">Initialize</span> state s<br>
        &nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-keyword">Repeat</span> (<span class="pseudo-keyword">for each</span> step):<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Choose action a from s using ε-greedy policy<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Take action a, observe reward r and next state s'<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-comment">// Off-policy: use MAX Q-value for update</span><br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Q(s,a) ← Q(s,a) + α [r + γ <span class="highlight-orange">max_a'</span> Q(s',a') − Q(s,a)]<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;s ← s'<br>
        &nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-keyword">Until</span> s is terminal<br>
        &nbsp;&nbsp;&nbsp;&nbsp;Decay ε
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  SARSA
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="theory-card">
    <h3>🟢 SARSA (On-Policy TD Control)</h3>
    <p>
        SARSA (<span class="highlight-teal">S</span>tate-<span class="highlight-teal">A</span>ction-<span class="highlight-teal">R</span>eward-<span class="highlight-teal">S</span>tate-<span class="highlight-teal">A</span>ction) 
        is an <span class="highlight-teal">on-policy</span> TD control algorithm. Unlike Q-Learning, 
        SARSA updates Q-values using the <strong>action actually chosen</strong> in the next state, 
        not the optimal action.
    </p>
    <br>
    <p><strong>Key characteristic:</strong> SARSA learns the value of the policy it is 
    <em>actually following</em>, including the exploration behavior. This makes SARSA 
    <span class="highlight-teal">more conservative</span> — it accounts for the possibility of 
    future exploratory (possibly suboptimal) actions.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("**SARSA Update Rule:**")
st.latex(r"Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ r + \gamma Q(s', a') - Q(s, a) \Big]")
st.markdown("*where a' is the **actual next action** chosen by the current policy (not the max)*")

st.markdown("""
<div class="theory-card">
    <h3>📝 SARSA Pseudocode</h3>
    <div class="pseudo-code">
        <span class="pseudo-keyword">Initialize</span> Q(s, a) = 0 <span class="pseudo-keyword">for all</span> s, a<br>
        <span class="pseudo-keyword">For each</span> episode:<br>
        &nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-func">Initialize</span> state s<br>
        &nbsp;&nbsp;&nbsp;&nbsp;Choose action a from s using ε-greedy policy<br>
        &nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-keyword">Repeat</span> (<span class="pseudo-keyword">for each</span> step):<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Take action a, observe reward r and next state s'<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Choose action a' from s' using ε-greedy policy<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-comment">// On-policy: use ACTUAL next action for update</span><br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Q(s,a) ← Q(s,a) + α [r + γ Q(s',<span class="highlight-teal">a'</span>) − Q(s,a)]<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;s ← s'; a ← a'<br>
        &nbsp;&nbsp;&nbsp;&nbsp;<span class="pseudo-keyword">Until</span> s is terminal<br>
        &nbsp;&nbsp;&nbsp;&nbsp;Decay ε
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="theory-card">
    <h3>⚔️ Q-Learning vs SARSA: Key Differences</h3>
    <table class="compare-table">
        <thead>
            <tr>
                <th>Feature</th>
                <th>🔶 Q-Learning</th>
                <th>🟢 SARSA</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Policy Type</strong></td>
                <td>Off-policy</td>
                <td>On-policy</td>
            </tr>
            <tr>
                <td><strong>Update Target</strong></td>
                <td>max<sub>a'</sub> Q(s', a')</td>
                <td>Q(s', a') — actual next action</td>
            </tr>
            <tr>
                <td><strong>Learning Style</strong></td>
                <td>Learns optimal policy regardless of exploration</td>
                <td>Learns policy that includes exploration behavior</td>
            </tr>
            <tr>
                <td><strong>Risk Behavior</strong></td>
                <td>More aggressive — ignores exploration risk</td>
                <td>More conservative — accounts for exploration</td>
            </tr>
            <tr>
                <td><strong>Convergence</strong></td>
                <td>Converges to Q* (optimal) with enough exploration</td>
                <td>Converges to Q<sup>π</sup> (policy-dependent)</td>
            </tr>
            <tr>
                <td><strong>Near Obstacles</strong></td>
                <td>May learn risky near-cliff paths</td>
                <td>Learns safer paths away from cliffs</td>
            </tr>
            <tr>
                <td><strong>Classic Example</strong></td>
                <td>Cliff Walking — walks along the cliff edge</td>
                <td>Cliff Walking — takes a safer detour</td>
            </tr>
        </tbody>
    </table>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  KEY CONCEPTS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="theory-card">
    <h3>📚 Key Concepts Explained</h3>
    
    <p><span class="highlight-orange">α (Alpha) — Learning Rate:</span>
    Controls how much new information overrides old Q-values. 
    High α (e.g., 0.5) means fast learning but instability. 
    Low α (e.g., 0.01) means slow but stable learning.</p>
    <br>
    
    <p><span class="highlight-teal">γ (Gamma) — Discount Factor:</span>
    Determines how much the agent values future rewards vs. immediate rewards. 
    γ = 0.99 means future rewards are almost as important as immediate ones.
    γ = 0 means the agent is completely short-sighted.</p>
    <br>
    
    <p><span class="highlight-purple">ε (Epsilon) — Exploration Rate:</span>
    Controls the exploration-exploitation trade-off. With probability ε, the agent 
    takes a random action (explores); otherwise, it takes the best known action (exploits).
    Epsilon is decayed over time so the agent explores more early and exploits more later.</p>
    <br>
    
    <p><span class="highlight-orange">Q-Table:</span>
    A table storing the estimated value of each state-action pair Q(s, a). 
    Each entry represents "how good" it is to take action a in state s.
    The agent updates this table through experience.</p>
    <br>
    
    <p><span class="highlight-teal">ε-Greedy Policy:</span>
    The exploration strategy used by both algorithms. With probability ε, choose a 
    random action; with probability 1−ε, choose the action with the highest Q-value.
    This balances exploration (trying new things) with exploitation (using known good actions).</p>
    <br>
    
    <p><span class="highlight-purple">TD Error (Temporal Difference Error):</span>
    The difference between the predicted Q-value and the updated target. 
    TD Error = [r + γ·Q(s',a')] − Q(s,a). As learning converges, TD errors decrease 
    toward zero, indicating the agent's predictions are becoming accurate.</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT DESIGN
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="theory-card">
    <h3>🏭 Environment Design</h3>
    <p>The warehouse environment is a custom grid-world with the following components:</p>
    <br>
    <table class="compare-table">
        <thead>
            <tr><th>Component</th><th>Symbol</th><th>Description</th></tr>
        </thead>
        <tbody>
            <tr><td><strong>Empty Cell</strong></td><td>◻️</td><td>Free space the robot can move through</td></tr>
            <tr><td><strong>Start Position</strong></td><td>🏁</td><td>Where the robot begins each episode</td></tr>
            <tr><td><strong>Goal Position</strong></td><td>🎯</td><td>Destination the robot must reach</td></tr>
            <tr><td><strong>Static Obstacle</strong></td><td>🧱</td><td>Permanent barriers (shelves, walls) — never move</td></tr>
            <tr><td><strong>Dynamic Obstacle</strong></td><td>⚡</td><td>Moving barriers that relocate every 5 episodes</td></tr>
            <tr><td><strong>Robot Agent</strong></td><td>🤖</td><td>The RL agent navigating the warehouse</td></tr>
        </tbody>
    </table>
    <br>
    <p><strong>State Space:</strong> Each cell (row, col) is a state. For an 8×8 grid, there are 64 possible states.</p>
    <p><strong>Action Space:</strong> 4 discrete actions — Up (↑), Down (↓), Left (←), Right (→).</p>
    <p><strong>Episode Termination:</strong> When the agent reaches the goal, hits the max step limit, or the episode is complete.</p>
    <p><strong>Path Validation:</strong> BFS ensures a valid path from start to goal always exists after obstacle placement.</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  REWARD STRUCTURE
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="theory-card">
    <h3>💰 Reward Structure</h3>
    <table class="compare-table">
        <thead>
            <tr><th>Event</th><th>Reward</th><th>Purpose</th></tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Reach Goal 🎯</strong></td>
                <td style="color:#00C853; font-weight:700;">+100</td>
                <td>Strong positive reward to incentivize goal-reaching</td>
            </tr>
            <tr>
                <td><strong>Hit Obstacle 🧱</strong></td>
                <td style="color:#FF1744; font-weight:700;">−10</td>
                <td>Heavy penalty to discourage obstacle collisions</td>
            </tr>
            <tr>
                <td><strong>Hit Wall 🚧</strong></td>
                <td style="color:#FFD600; font-weight:700;">−5</td>
                <td>Penalty for trying to move out of bounds</td>
            </tr>
            <tr>
                <td><strong>Move Closer to Goal</strong></td>
                <td style="color:#7B68EE; font-weight:700;">−0.5</td>
                <td>Reduced penalty to encourage progress toward goal</td>
            </tr>
            <tr>
                <td><strong>Move Away from Goal</strong></td>
                <td style="color:#FF6B35; font-weight:700;">−1.0</td>
                <td>Standard step penalty for non-productive movement</td>
            </tr>
        </tbody>
    </table>
    <br>
    <p>
        The reward function uses <strong>reward shaping</strong> — giving slightly different step 
        penalties based on whether the agent moves closer to or farther from the goal. This 
        helps the agent learn faster by providing directional guidance without explicitly 
        telling it which way to go.
    </p>
</div>
""", unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#5A6270; font-size:0.8rem; margin-top:3rem;
            padding:1.5rem 0; border-top:1px solid #2A3244;">
    Dynamic Warehouse Robot Navigation · Q-Learning & SARSA ·
    Reinforcement Learning Project
</div>
""", unsafe_allow_html=True)
