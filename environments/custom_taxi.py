import os
import sys
import copy
import random
import numpy as np

import gymnasium as gym

from gymnasium import spaces
from gymnasium.envs.toy_text.utils import categorical_sample

sys.path.insert(0, os.getcwd())

MAP = [
    "+---------+",
    "|R: | : :G|",
    "| : | : : |",
    "| : : : : |",
    "| | : | : |",
    "|Y| : |B: |",
    "+---------+",
]

class CustomTaxi(gym.Env):

    def __init__(self, cfg) -> None:
        super().__init__()

        self.reward_space       = cfg.reward_set
        self.nrows              = cfg.nrows
        self.ncols              = cfg.ncols
        num_states              = cfg.nstates
        self.init_state_distrib = np.zeros(num_states)
        self.locs               = cfg.locs
        self.nlocs = nlocs      = len(self.locs)
        self.map                = MAP
        self.num_actions        = 6
        self.action_space       = spaces.Discrete(self.num_actions)
        
        max_row = self.nrows - 1
        max_col = self.ncols - 1
        self.P = {}
        self.encoder = {}
        self.decoder = {}

        self.action     = None
        self.obs        = None
        self.reward     = None

        locs = self.locs
        count = 0
        for row in range(self.nrows):
            for col in range(self.ncols):
                for pass_idx in range(len(locs) + 1):
                    for dest_idx in range(len(locs)):
                        state = (row, col, pass_idx, dest_idx)
                        self.encoder[state] = count
                        self.decoder[count] = state
                        count += 1
                        if pass_idx < nlocs and pass_idx != dest_idx:
                            self.init_state_distrib[self.encoder[state]] += 1
                        for action in range(self.num_actions):
                            if state not in self.P:
                                self.P[state] = {action: [] for 
                                        action in range(self.num_actions)}

                            new_row, new_col, new_pass_idx = row, col, pass_idx
                            reward = self.reward_set[1]
                            done = False
                            taxi_loc = (row, col)

                            if action == 0:
                                new_row = min(row + 1, max_row)
                            elif action == 1:
                                new_row = max(row - 1, 0)
                            if action == 2 and self.map[1+row, 2*col+2] == b":":
                                new_col = min(col + 1, max_col)
                            elif action == 3 and self.map[1+row, 2*col] == b":":
                                new_col = max(col - 1, 0)
                            elif action == 4:
                                if pass_idx < nlocs and taxi_loc == self.locs[pass_idx]:
                                    new_pass_idx = nlocs
                                else:
                                    reward = self.reward_set[0]
                            elif action == 5:
                                if (taxi_loc == locs[dest_idx]) and pass_idx == nlocs:
                                    new_pass_idx = dest_idx
                                    done = True
                                    reward = self.reward_set[2]
                                elif (taxi_loc in self.locs) and pass_idx == nlocs:
                                    new_pass_idx = self.locs.index(taxi_loc)
                                else:
                                    reward = self.reward_set[0]
                            new_state = (
                                new_row, new_col, new_pass_idx, dest_idx
                            )
                            self.P[state][action].append((1.0, new_state, reward, done))

        self.init_state_distrib /= self.init_state_distrib.sum()
        self.observation_space  = spaces.Discrete(num_states)

    def step(self, action):
        transitions = self.P[self.obs][action]
        i = categorical_sample([t[0] for t in transitions], self.np_random)
        p, s, r, t = transitions[i]
        self.obs = s
        self.reward = r
        self.action = action

        return s, r, t, False, None

    def reset(self):
        s0 = categorical_sample(self.init_state_distrib, self.np_random)
        self.obs = self.decode(s0)
        self.reward = self.reward_space[1]
        self.action = None

    def render(self):
        pass