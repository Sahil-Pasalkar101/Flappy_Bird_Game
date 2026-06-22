import flappy_bird_gymnasium
import torch
import gymnasium as gym
from DQN import DQN
from exprience_replay import ReplayMemory
import itertools
import yaml
import torch.nn as nn
import torch.optim as optim

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


class Agent:
    def __init__(self,param_set):
        with open("parameters.yamal","r") as f:
            all_param_set = yaml.safe_load(f)
            param = all_param_set[param_set]
            
        self.alpha = param["alpha"]
        self.gamma = param["gamma"]
        self.epsilon_int = param["epsilon_int"]
        self.epsilon_mint = param["epsilon_mint"]
        self.replayMemory_size = param[" replayMemory_size"]
        self.epsilon_decay = param["epsilon_decay"]
        self.mini_batch_size = param["mini_batch_size"]
        self.network_sync_rate = param["network_sync_rate"]
        self.reward_threhold = param["reward_threhold"]
 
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

    