"""
Dynamic Warehouse Grid-World Environment for Reinforcement Learning.

Simulates a warehouse floor where a robot must navigate from a start position
to a goal position while avoiding static and dynamic obstacles. The environment
supports configurable grid sizes, obstacle densities, and dynamic obstacle movement.
"""

import numpy as np
import random
from collections import deque
import copy

# ─── Cell Types ──────────────────────────────────────────────────────────────
EMPTY = 0
STATIC_OBSTACLE = 1
DYNAMIC_OBSTACLE = 2
START = 3
GOAL = 4

# ─── Actions ─────────────────────────────────────────────────────────────────
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

ACTION_NAMES = ['↑', '↓', '←', '→']
ACTION_LABELS = ['Up', 'Down', 'Left', 'Right']
ACTION_DELTAS = {
    UP:    (-1,  0),
    DOWN:  ( 1,  0),
    LEFT:  ( 0, -1),
    RIGHT: ( 0,  1),
}


class WarehouseEnv:
    """
    A dynamic grid-world environment representing a warehouse floor.
    
    The robot (agent) starts at a designated start cell and must navigate
    to the goal cell while avoiding obstacles. Dynamic obstacles can move
    between episodes to simulate a changing warehouse layout.
    
    Parameters
    ----------
    grid_size : int
        Size of the square grid (grid_size x grid_size).
    num_static : int
        Number of static (permanent) obstacles.
    num_dynamic : int
        Number of dynamic (moving) obstacles.
    start : tuple
        (row, col) starting position of the agent.
    goal : tuple or None
        (row, col) goal position. Defaults to bottom-right corner.
    dynamic_mode : bool
        If True, dynamic obstacles move between episodes.
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(self, grid_size=8, num_static=6, num_dynamic=3,
                 start=(0, 0), goal=None, dynamic_mode=True, seed=42):
        self.grid_size = grid_size
        self.start = start
        self.goal = goal if goal is not None else (grid_size - 1, grid_size - 1)
        self.num_static = min(num_static, (grid_size * grid_size) // 3)
        self.num_dynamic = min(num_dynamic, (grid_size * grid_size) // 6)
        self.dynamic_mode = dynamic_mode
        self.seed = seed
        
        self.static_obstacles = set()
        self.dynamic_obstacles = []
        self.agent_pos = self.start
        self.steps = 0
        self.max_steps = grid_size * grid_size * 3
        self.episode_count = 0
        
        # Initialize random state
        self._rng = random.Random(seed)
        self._np_rng = np.random.RandomState(seed)
        
        self._generate_environment()

    def _generate_environment(self):
        """Generate the warehouse layout with obstacles ensuring a valid path exists."""
        all_positions = [
            (r, c) for r in range(self.grid_size) for c in range(self.grid_size)
        ]
        # Remove start and goal from available positions
        reserved = {self.start, self.goal}
        available = [p for p in all_positions if p not in reserved]
        self._rng.shuffle(available)
        
        # Place static obstacles
        static_count = min(self.num_static, len(available))
        self.static_obstacles = set(available[:static_count])
        
        # Place dynamic obstacles from remaining positions
        remaining = [p for p in available if p not in self.static_obstacles]
        dynamic_count = min(self.num_dynamic, len(remaining))
        self.dynamic_obstacles = remaining[:dynamic_count]
        
        # Ensure a valid path exists
        self._ensure_path_exists()

    def _ensure_path_exists(self):
        """Use BFS to verify path exists; remove obstacles if blocked."""
        max_attempts = 50
        attempt = 0
        while not self._has_path() and attempt < max_attempts:
            attempt += 1
            if self.dynamic_obstacles:
                self.dynamic_obstacles.pop()
            elif self.static_obstacles:
                self.static_obstacles.pop()

    def _has_path(self):
        """BFS check for path from start to goal."""
        obstacles = self.static_obstacles | set(self.dynamic_obstacles)
        visited = {self.start}
        queue = deque([self.start])
        
        while queue:
            pos = queue.popleft()
            if pos == self.goal:
                return True
            for action in range(4):
                dr, dc = ACTION_DELTAS[action]
                nr, nc = pos[0] + dr, pos[1] + dc
                next_pos = (nr, nc)
                if (0 <= nr < self.grid_size and 0 <= nc < self.grid_size
                        and next_pos not in visited and next_pos not in obstacles):
                    visited.add(next_pos)
                    queue.append(next_pos)
        return False

    def reset(self, move_obstacles=True):
        """
        Reset environment for a new episode.
        
        Parameters
        ----------
        move_obstacles : bool
            If True and dynamic_mode is enabled, move dynamic obstacles.
            
        Returns
        -------
        tuple
            The starting state (row, col).
        """
        self.agent_pos = self.start
        self.steps = 0
        self.episode_count += 1
        
        if self.dynamic_mode and move_obstacles and self.episode_count % 5 == 0:
            self._move_dynamic_obstacles()
        
        return self.agent_pos

    def _move_dynamic_obstacles(self):
        """Relocate dynamic obstacles to random valid positions."""
        occupied = self.static_obstacles | {self.start, self.goal, self.agent_pos}
        available = [
            (r, c) for r in range(self.grid_size) for c in range(self.grid_size)
            if (r, c) not in occupied
        ]
        
        self._rng.shuffle(available)
        new_dynamic = available[:len(self.dynamic_obstacles)]
        self.dynamic_obstacles = new_dynamic
        self._ensure_path_exists()

    def step(self, action):
        """
        Execute one action in the environment.
        
        Parameters
        ----------
        action : int
            Action to take (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT).
            
        Returns
        -------
        tuple
            (next_state, reward, done, info)
        """
        self.steps += 1
        dr, dc = ACTION_DELTAS[action]
        nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc
        next_pos = (nr, nc)
        
        info = {
            'hit_wall': False,
            'hit_obstacle': False,
            'reached_goal': False,
            'steps': self.steps,
        }
        
        # ── Out of bounds ────────────────────────────────────────────────
        if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
            info['hit_wall'] = True
            done = self.steps >= self.max_steps
            return self.agent_pos, -5.0, done, info
        
        # ── Hit obstacle ─────────────────────────────────────────────────
        all_obstacles = self.static_obstacles | set(self.dynamic_obstacles)
        if next_pos in all_obstacles:
            info['hit_obstacle'] = True
            done = self.steps >= self.max_steps
            return self.agent_pos, -10.0, done, info
        
        # ── Reached goal ─────────────────────────────────────────────────
        if next_pos == self.goal:
            info['reached_goal'] = True
            self.agent_pos = next_pos
            return self.agent_pos, 100.0, True, info
        
        # ── Normal move ──────────────────────────────────────────────────
        old_dist = abs(self.agent_pos[0] - self.goal[0]) + abs(self.agent_pos[1] - self.goal[1])
        new_dist = abs(next_pos[0] - self.goal[0]) + abs(next_pos[1] - self.goal[1])
        
        reward = -0.5 if new_dist < old_dist else -1.0
        self.agent_pos = next_pos
        done = self.steps >= self.max_steps
        
        return self.agent_pos, reward, done, info

    def get_grid(self):
        """Return a 2D numpy array representing the current grid state."""
        grid = np.full((self.grid_size, self.grid_size), EMPTY, dtype=np.float64)
        for obs in self.static_obstacles:
            grid[obs] = STATIC_OBSTACLE
        for obs in self.dynamic_obstacles:
            grid[obs] = DYNAMIC_OBSTACLE
        grid[self.start] = START
        grid[self.goal] = GOAL
        return grid

    def get_all_obstacles(self):
        """Return the union of all obstacle positions."""
        return self.static_obstacles | set(self.dynamic_obstacles)

    def get_optimal_path(self, agent=None):
        """
        Find the shortest path using BFS (for comparison) or the
        agent's learned policy.
        
        Parameters
        ----------
        agent : object or None
            If provided, follow the agent's greedy policy to trace the path.
            
        Returns
        -------
        list
            List of (row, col) positions forming the path.
        """
        if agent is not None:
            return self._trace_policy_path(agent)
        return self._bfs_path()

    def _bfs_path(self):
        """Shortest path via BFS."""
        obstacles = self.static_obstacles | set(self.dynamic_obstacles)
        visited = {self.start: None}
        queue = deque([self.start])
        
        while queue:
            pos = queue.popleft()
            if pos == self.goal:
                path = []
                while pos is not None:
                    path.append(pos)
                    pos = visited[pos]
                return list(reversed(path))
            for action in range(4):
                dr, dc = ACTION_DELTAS[action]
                nr, nc = pos[0] + dr, pos[1] + dc
                next_pos = (nr, nc)
                if (0 <= nr < self.grid_size and 0 <= nc < self.grid_size
                        and next_pos not in visited and next_pos not in obstacles):
                    visited[next_pos] = pos
                    queue.append(next_pos)
        return [self.start]

    def _trace_policy_path(self, agent):
        """Follow the agent's greedy policy from start to goal."""
        path = [self.start]
        pos = self.start
        visited_set = {self.start}
        max_trace_steps = self.grid_size * self.grid_size * 2
        
        for _ in range(max_trace_steps):
            if pos == self.goal:
                break
            action = agent.get_best_action(pos)
            dr, dc = ACTION_DELTAS[action]
            nr, nc = pos[0] + dr, pos[1] + dc
            next_pos = (nr, nc)
            
            obstacles = self.static_obstacles | set(self.dynamic_obstacles)
            if (not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size)
                    or next_pos in obstacles or next_pos in visited_set):
                break
            
            pos = next_pos
            path.append(pos)
            visited_set.add(pos)
        
        return path

    def copy(self):
        """Return a deep copy of this environment."""
        return copy.deepcopy(self)

    @property
    def state_space_size(self):
        return self.grid_size * self.grid_size

    @property
    def action_space_size(self):
        return 4

    def __repr__(self):
        return (f"WarehouseEnv(grid={self.grid_size}x{self.grid_size}, "
                f"static={len(self.static_obstacles)}, "
                f"dynamic={len(self.dynamic_obstacles)}, "
                f"agent={self.agent_pos}, goal={self.goal})")
