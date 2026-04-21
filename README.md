# Warehouse RL Navigator

Here is a comprehensive overview of the **Warehouse RL Navigator** project, covering its architecture, problem statement, the algorithms used, environment layout, features, and execution steps.

## 📋 Problem Statement & Objectives

**Problem Statement:** 
Modern warehouse automation systems rely heavily on autonomous robots to move items safely and efficiently. A crucial challenge in this domain is **Dynamic Path Planning**. Traditional algorithms (like A* or Dijkstra's) pre-calculate fixed paths and break down or become highly inefficient when obstacles suddenly appear, disappear, or move (e.g., people walking, forklifts shifting, dropped items).

**Objectives:**
To solve this, the project employs **Reinforcement Learning (RL)**, allowing the robot (agent) to *learn* through simulation rather than following a static path. The objectives are to:
1. Teach an agent to navigate a grid from a Start `[S]` to a Goal `[G]` while autonomously avoiding static and sweeping dynamic obstacles.
2. Implement and actively compare two distinct RL algorithms: **Q-Learning** (off-policy) and **SARSA** (on-policy).
3. Visualize the learned policies, Q-value heatmaps, and reward convergence in an interactive dashboard to better understand *how* the agent learns.

## 📦 Dataset & Environment

**Dataset Used:** 
**There is no external dataset imported (like CSV or SQL data).** Instead, the project generates data in real-time by simulating a **Grid-World Warehouse Environment** (`warehouse_env.py`).

**How the Environment Works:**
1. **The Grid Space:** A customizable 2D grid matrix (e.g., 8x8 or 10x10) representing the warehouse floor.
2. **Entities:** 
   - `START (🤖)`: The robot's starting position.
   - `GOAL (🎯)`: The target destination.
   - `STATIC OBSTACLES (🧱)`: Permanent walls or shelves.
   - `DYNAMIC OBSTACLES (⚡)`: Objects that change position every few episodes to simulate a shifting warehouse.
3. **Reward System (Feedback Loop):** 
   - `+100` for reaching the goal.
   - `-10` for hitting an obstacle (terminates the episode).
   - `-5` for hitting the boundaries (terminates the episode).
   - A step penalty (`-0.5` if moving closer to the goal, `-1.0` if moving further) to encourage taking the shortest path.

## 🛠️ Techniques & Algorithms

The artificial intelligence engine leverages Tabular Reinforcement Learning using an Epsilon-Greedy Exploration strategy.

1. **Q-Learning (Off-Policy TD Control)**
   - **How it works:** It updates its knowledge (Q-Table) using the maximum possible reward for the *next* state, assuming it will take the best possible action next, even if it might randomly explore now.
   - **Characteristics:** Aggressive and greedy. It learns the absolute shortest path but risks hitting obstacles while still exploring.
2. **SARSA (On-Policy TD Control)**
   - **How it works:** It updates its Q-Table using the action it *actually* takes in the next state.
   - **Characteristics:** Defensive and conservative. Since it accounts for the chance of random exploration causing it to hit a wall, SARSA's pathways typically stay further away from danger zones (obstacles/walls).

## ⚙️ How It Works (Project Architecture)

The project is built as a modular machine learning pipeline with a Streamlit front-end:

* **`environment/warehouse_env.py`**: The Physics Engine. Manages the core grid state, obstacle placement (using a BFS check to ensure paths are never fully blocked), step mechanics, boundary checks, and reward outputs.
* **`algorithms/q_learning.py & sarsa.py`**: The "Brains". Contain logic to select actions, update Q-tables using TD errors, apply epsilon-decay over time, and output the final learned policy grids.
* **`utils/visualization.py`**: The graphing engine built on **Plotly**. Formats the complex arrays into heatmaps, line charts, agent paths, and performance comparisons.
* **UI Pages (`/pages` & `app.py`)**: The user interface. Separates concerns gracefully by dedicating distinct pages to Environment Config, Training loops, and Analytics Results.

## 🚀 Features & Outputs

The application renders features beautifully through the Streamlit interactive dashboard:

#### 1. Interactive Configurator (`1_Environment.py`)
Users can dynamically dictate grid size, static blocker density, and turn dynamic blockers ON/OFF to simulate varying levels of difficulty.

#### 2. Live Training Dashboard (`2_Training.py`)
Allows hyperparameter tuning in real time:
- **Learning Rate ($\alpha$)**: How quickly old behavior is discarded.
- **Discount Factor ($\gamma$)**: Heavily values future goals versus immediate rewards.
- **Exploration Rate ($\epsilon$)**: Probability the agent explores randomly vs using memory. 

You can watch the training metrics converge live.

#### 3. Analytics & Visualization Outputs (`3_Results.py`)
Provides detailed insights covering:
* **Q-Value Heatmaps:** A gradient map showing which tiles of the map the robot values highest.
* **Learned Policy Map:** A grid populated with direction arrows (↑, ↓, ←, →), indicating what direction the robot will decide natively if dropped on *any* tile on the map.
* **Convergence Curves:** Graphs monitoring "Total Reward over Episodes," "Steps Taken," and "TD Error Convergence" utilizing smoothing moving averages.
* **Path Overlays:** A comparison chart laying the actual drawn paths of Q-Learning, SARSA, and mathematical Shortest Path (BFS) on top of each other.

## 🏃 How to Run the Application

Since the repository incorporates multiple pages and configurations, it must be launched with the Streamlit CLI. 

1. Ensure your dependencies are installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute the application:
   ```bash
   streamlit run app.py
   ```
3. A local server will instantiate, and the web interface will automatically open in your default browser at `http://localhost:8501`.
