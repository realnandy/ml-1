"""
SARSA Agent for Warehouse Navigation.

SARSA (State-Action-Reward-State-Action) is an on-policy temporal difference
(TD) control algorithm. Unlike Q-Learning, SARSA updates Q-values using the
action actually chosen in the next state (following the current policy),
making it "on-policy." This means SARSA learns the value of the policy it
is actually following, including exploration behavior.

Update rule:
    Q(s, a) ← Q(s, a) + α [r + γ Q(s', a') − Q(s, a)]
    
where a' is the action actually selected by the current policy in state s'.
"""

import numpy as np
import random


class SARSAAgent:
    """
    SARSA (On-Policy TD Control) Agent.
    
    Parameters
    ----------
    action_space : int
        Number of possible actions.
    alpha : float
        Learning rate (step size).
    gamma : float
        Discount factor for future rewards.
    epsilon : float
        Initial exploration rate.
    epsilon_decay : float
        Multiplicative decay applied to epsilon each episode.
    epsilon_min : float
        Minimum exploration rate.
    """

    def __init__(self, action_space=4, alpha=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.q_table = {}
        self.action_space = action_space
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_start = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.training_history = []
        self.name = "SARSA"

    def get_q_value(self, state, action):
        """Get the Q-value for a state-action pair."""
        return self.q_table.get((state, action), 0.0)

    def get_q_values(self, state):
        """Get Q-values for all actions in a given state."""
        return [self.get_q_value(state, a) for a in range(self.action_space)]

    def choose_action(self, state):
        """Select action using epsilon-greedy policy."""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_space - 1)
        q_values = self.get_q_values(state)
        max_q = max(q_values)
        best_actions = [a for a, q in enumerate(q_values) if q == max_q]
        return random.choice(best_actions)

    def get_best_action(self, state):
        """Select the greedy (best) action for a given state."""
        q_values = self.get_q_values(state)
        return int(np.argmax(q_values))

    def update(self, state, action, reward, next_state, next_action, done):
        """
        Update Q-value using the SARSA update rule.
        
        Uses Q(s', a') where a' is the actual next action (on-policy).
        
        Returns
        -------
        float
            Absolute TD error.
        """
        q_next = self.get_q_value(next_state, next_action) if not done else 0.0
        current_q = self.get_q_value(state, action)
        td_target = reward + self.gamma * q_next
        td_error = td_target - current_q
        new_q = current_q + self.alpha * td_error
        self.q_table[(state, action)] = new_q
        return abs(td_error)

    def decay_epsilon(self):
        """Apply epsilon decay after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train_episode(self, env):
        """
        Train the agent for one complete episode using SARSA.
        
        The key difference from Q-Learning is that SARSA selects the
        next action BEFORE updating, and uses that actual next action
        in the TD target.
        
        Parameters
        ----------
        env : WarehouseEnv
            The environment to train in.
            
        Returns
        -------
        dict
            Episode statistics including reward, steps, success, etc.
        """
        state = env.reset()
        action = self.choose_action(state)
        total_reward = 0.0
        steps = 0
        td_errors = []
        done = False
        trajectory = [state]
        
        while not done:
            next_state, reward, done, info = env.step(action)
            next_action = self.choose_action(next_state)
            td_error = self.update(state, action, reward, next_state, next_action, done)
            td_errors.append(td_error)
            
            state = next_state
            action = next_action
            total_reward += reward
            steps += 1
            trajectory.append(state)
        
        self.decay_epsilon()
        
        episode_data = {
            'total_reward': total_reward,
            'steps': steps,
            'epsilon': self.epsilon,
            'success': info.get('reached_goal', False),
            'avg_td_error': float(np.mean(td_errors)) if td_errors else 0.0,
            'max_td_error': float(np.max(td_errors)) if td_errors else 0.0,
            'trajectory': trajectory,
        }
        self.training_history.append(episode_data)
        return episode_data

    def reset_training(self):
        """Reset Q-table and training history."""
        self.q_table = {}
        self.training_history = []
        self.epsilon = self.epsilon_start

    def get_policy(self, grid_size):
        """
        Extract the learned policy for the entire grid.
        
        Returns
        -------
        dict
            Mapping from (row, col) → best action index.
        """
        policy = {}
        for r in range(grid_size):
            for c in range(grid_size):
                state = (r, c)
                q_values = self.get_q_values(state)
                if any(q != 0 for q in q_values):
                    policy[state] = int(np.argmax(q_values))
        return policy

    def get_max_q_grid(self, grid_size):
        """
        Get the max Q-value for each cell in the grid.
        
        Returns
        -------
        np.ndarray
            grid_size x grid_size array of max Q-values.
        """
        q_grid = np.zeros((grid_size, grid_size))
        for r in range(grid_size):
            for c in range(grid_size):
                q_values = self.get_q_values((r, c))
                q_grid[r, c] = max(q_values)
        return q_grid
