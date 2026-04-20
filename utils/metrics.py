"""
Training Metrics Tracker.

Collects, processes, and exports training metrics for RL agents.
Computes rolling averages, success rates, and comparison statistics.
"""

import numpy as np
import pandas as pd
import os


class TrainingMetrics:
    """
    Utility class to process and export training statistics.
    """

    @staticmethod
    def history_to_dataframe(history, algorithm_name="Agent"):
        """
        Convert a training history list to a Pandas DataFrame.
        
        Parameters
        ----------
        history : list of dict
            Training history from an agent.
        algorithm_name : str
            Name label for the algorithm.
            
        Returns
        -------
        pd.DataFrame
        """
        if not history:
            return pd.DataFrame()
        
        df = pd.DataFrame(history)
        df['episode'] = range(1, len(df) + 1)
        df['algorithm'] = algorithm_name
        
        # Rolling averages (window = 10% of episodes, min 5)
        window = max(5, len(df) // 10)
        df['reward_ma'] = df['total_reward'].rolling(window=window, min_periods=1).mean()
        df['steps_ma'] = df['steps'].rolling(window=window, min_periods=1).mean()
        df['success_rate'] = df['success'].rolling(window=window, min_periods=1).mean() * 100
        df['td_error_ma'] = df['avg_td_error'].rolling(window=window, min_periods=1).mean()
        
        # Remove trajectory column for export (too large)
        if 'trajectory' in df.columns:
            df = df.drop(columns=['trajectory'])
        
        return df

    @staticmethod
    def compute_summary(history, algorithm_name="Agent"):
        """
        Compute summary statistics from training history.
        
        Returns
        -------
        dict
            Summary statistics.
        """
        if not history:
            return {}
        
        rewards = [ep['total_reward'] for ep in history]
        steps_list = [ep['steps'] for ep in history]
        successes = [ep['success'] for ep in history]
        td_errors = [ep['avg_td_error'] for ep in history]
        
        # Find convergence point (first episode where rolling success > 80%)
        window = max(5, len(history) // 10)
        success_series = pd.Series(successes).rolling(window=window, min_periods=1).mean()
        convergence_ep = None
        for i, val in enumerate(success_series):
            if val >= 0.8:
                convergence_ep = i + 1
                break
        
        return {
            'algorithm': algorithm_name,
            'total_episodes': len(history),
            'final_reward': float(np.mean(rewards[-20:])) if len(rewards) >= 20 else float(np.mean(rewards)),
            'best_reward': float(np.max(rewards)),
            'avg_reward': float(np.mean(rewards)),
            'final_steps': float(np.mean(steps_list[-20:])) if len(steps_list) >= 20 else float(np.mean(steps_list)),
            'min_steps': int(np.min(steps_list)),
            'avg_steps': float(np.mean(steps_list)),
            'overall_success_rate': float(np.mean(successes) * 100),
            'final_success_rate': float(np.mean(successes[-50:]) * 100) if len(successes) >= 50 else float(np.mean(successes) * 100),
            'avg_td_error': float(np.mean(td_errors)),
            'final_td_error': float(np.mean(td_errors[-20:])) if len(td_errors) >= 20 else float(np.mean(td_errors)),
            'convergence_episode': convergence_ep,
        }

    @staticmethod
    def save_to_csv(history, filepath, algorithm_name="Agent"):
        """Save training history to CSV file."""
        df = TrainingMetrics.history_to_dataframe(history, algorithm_name)
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        df.to_csv(filepath, index=False)
        return filepath

    @staticmethod
    def combine_histories(q_history, sarsa_history):
        """
        Combine Q-Learning and SARSA histories into one DataFrame.
        
        Returns
        -------
        pd.DataFrame
        """
        df_q = TrainingMetrics.history_to_dataframe(q_history, "Q-Learning")
        df_s = TrainingMetrics.history_to_dataframe(sarsa_history, "SARSA")
        return pd.concat([df_q, df_s], ignore_index=True)
