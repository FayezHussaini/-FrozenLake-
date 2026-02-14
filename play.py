import gymnasium as gym
import numpy as np
import time

# Load trained Q-table
q_table = np.load("q_table.npy")

env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="human")

 
done = False
total_reward = 0

while not done:
    action = np.argmax(q_table[state])
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    total_reward += reward
    time.sleep(0.3)  # slow it down so you can see it

print("Total reward:", total_reward)
env.close()
