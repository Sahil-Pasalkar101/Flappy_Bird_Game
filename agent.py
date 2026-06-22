import flappy_bird_gymnasium
import torch
import gymnasium as gym
from DQN import DQN
from exprience_replay import ReplayMemory
import itertools
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def run(self,is_training = True,render=False):
    env = gym.make("FlappyBird-v0", render_mode="human" if render else None)
    num_states = env.observation_space.shape[0] # input dimentions
    num_actions = env.action_space.n # Output 
    policy_dqn = DQN(num_states,num_actions)
    state, _ = env.reset()
    episodes_rewards = 0
    terminated = False
    if is_training :
        memory = ReplayMemory(10000)
        
for episodes in itertools.count():
    while not terminated:
        # Next action:
        # (feed the observation to your agent here)
        action = env.action_space.sample()

        # Processing:
        next_state, reward, terminated, _, _ = env.step(action)
        if is_training:
           memory.append(state,action,next_state,reward,terminated)
           
           state = next_state
        # Checking if the player is still alive
        if terminated:
            break

    