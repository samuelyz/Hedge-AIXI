import os
import sys
import util
import gymnasium as gym

from gymnasium import spaces
from gymnasium.envs.toy_text.utils import categorical_sample

sys.path.insert(0, os.getcwd())

action_enum = util.enum('Fold', 'Bet')

aFold = action_enum.Fold
aBet  = action_enum.Bet

action_text = {aFold: "Fold", aBet: "Bet"}


class MultiplesJackpot(gym.Env):

    def __init__(self, cfg) -> None:
        super().__init__()

        self.multiples          = cfg.multiples
        self.episode_length     = cfg.episode_length
        self.switch             = cfg.switch
        self.p                  = 0.7
        self.q                  = 0.7
        self.R                  = 1
        self.t                  = None

        self.num_actions        = 2
        self.action_space       = spaces.Discrete(self.num_actions)
        self.observation_space  = spaces.Discrete(n=3, start=-1)
        self.reward_space       = spaces.Discrete(n=3, start=-1)

    def step(self, action):
        if action == aFold or self.t == 0:
            obs = reward = 0
        else:
            bingo = False
            for z in self.multiples:
                if (self.t % z) == 0:
                    bingo = True

            if bingo:
                if self.np_random.random() < self.p:
                    reward = obs = self.R
                else:
                    reward = obs = 0
            else:
                if self.np_random.random() < self.q:
                    reward = obs = -1
                else:
                    reward = obs = 0
            
        self.t += 1
        done = self.t > self.episode_length
        return obs, reward, done, False, None

    def reset(self):
        self.t = 0
        if self.switch:
            self.R = self.np_random.choice([-1,1])
        self.t = 0

        return 0, None

    def action_text(self, action):
        return action_text[action]
    
    def obs_text(self, observation):
        return f"{observation}"

    def render(self):
        pass