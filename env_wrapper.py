import gymnasium as gym
import numpy as np

class DenseRewardOneHotWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.n_states = env.observation_space.n

        # Replace observation space with one-hot vector space
        self.observation_space = gym.spaces.Box(
            low=0, high=1, shape=(self.n_states,), dtype=np.float32
        )
        self.grid_size = int(np.sqrt(self.n_states))

    def one_hot(self, state):
        vec = np.zeros(self.n_states, dtype=np.float32)
        vec[state] = 1.0
        return vec
    
    def manhattan_distance_to_goal(self, state: int) -> int:
        """
        Computes Manhattan distance from the current state to the goal
        in an N×N FrozenLake grid.
        """
        # Convert flat index to 2D coordinates
        row, col = divmod(state, self.grid_size)

        # Goal is bottom-right
        goal_row, goal_col = self.grid_size - 1, self.grid_size - 1

        # Manhattan distance
        return np.linalg.norm([row - goal_row, col - goal_col])

    def step(self, action):
        old_state = self.env.unwrapped.s  # integer state BEFORE step

        next_state, _, terminated, truncated, info = self.env.step(action)

        # Compute dense reward
        d_old = self.manhattan_distance_to_goal(old_state)
        d_new = self.manhattan_distance_to_goal(next_state)
        reward = d_old - d_new
  

        if terminated or truncated:
            if next_state == self.env.observation_space.n - 1:
                reward += 1.0  # bonus for reaching goal

        return self.one_hot(next_state), reward, terminated, truncated, info

    def reset(self, **kwargs):
        state, info = self.env.reset(**kwargs)
        return self.one_hot(state), info


