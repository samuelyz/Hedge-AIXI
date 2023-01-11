import os
import random
import sys
import numpy as np
import gymnasium as gym

from gymnasium import spaces

import util

action_enum = util.enum('aRock', 'aPaper', 'aScissors')

aRock = action_enum.aRock
aPaper = action_enum.aPaper
aScissors = action_enum.aScissors

action_text = {aRock:'Rock', aPaper:'Paper', aScissors:'Scissors'}


class RPS(gym.Env):

    def __init__(self, cfg) -> None:
        super().__init__()

        self.num_actions        = 3
        self.episode_length     = cfg.episode_length
        self.switch             = cfg.switch
        self.bias               = aRock
        self.action_space       = spaces.Discrete(self.num_actions)
        self.observation_space  = spaces.Discrete(self.num_actions)
        self.reward_space       = cfg.reward_set

        self.prev_obs           = None
        self.prev_reward        = None
        self.t                  = None


    def step(self, action):

        # Generate new observation
        obs = self.observation_space.sample()
        if (self.prev_obs == self.bias) and (self.prev_reward == 0):
            obs = self.bias
        
        # Generate reward
        if action == obs:
            reward = self.reward_space[1]
        elif action == aRock:
            reward = self.reward_space[2] if obs == aScissors else self.reward_space[0]
        elif action == aScissors:
            reward = self.reward_space[2] if obs == aPaper else self.reward_space[0]
        elif action == aPaper:
            reward = self.reward_space[2] if obs == aRock else self.reward_space[0]

        # Maintain
        self.prev_obs = obs
        self.prev_reward = reward
        self.t += 1
        done = self.t > self.episode_length

        return obs, reward, done, False, None

    def reset(self):
        self.t = 0
        if self.switch:
            self.bias = self.observation_space.sample()
        
        obs = self.observation_space.sample()
        self.prev_obs = obs
        return obs, None

    def render(self):
        pass

    def action_text(self, action):
        return action_text[action]

    def obs_text(self, obs):
        return action_text[obs]