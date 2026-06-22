import flappy_bird_gymnasium
import torch
import gymnasium as gym
from DQN import DQN

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def run():
    env = gym.make("FlappyBird-v0", render_mode="human")
    state, _ = env.reset()

    while True:
        # Next action:
        # (feed the observation to your agent here)
        action = env.action_space.sample()

        # Processing:
        next_state, reward, terminated, _, _ = env.step(action)

        # Checking if the player is still alive
        if terminated:
            break

    env.close()