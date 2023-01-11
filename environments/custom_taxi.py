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

action_text = {0:"South",
                1:"North",
                2:"East",
                3:"West",
                4:"PickupPassenger",
                5:"DropOffPassenger"
                }

def process_map(map):
    return np.array([list(x) for x in map], dtype="c")

class CustomTaxi(gym.Env):

    def __init__(self, cfg) -> None:
        super().__init__()

        self.nrows              = cfg.nrows
        self.ncols              = cfg.ncols
        num_states              = cfg.nstates
        self.episode_length     = cfg.episode_length
        self.init_state_distrib = np.zeros(num_states)
        self.locs               = cfg.locs
        self.nlocs = nlocs      = len(self.locs)
        self.map                = process_map(cfg.map)
        self.num_actions        = 6
        self.action_space       = spaces.Discrete(self.num_actions)
        self.reward_space       = cfg.reward_set
        
        self.t = None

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
                            reward = self.reward_space[1]
                            done = False
                            taxi_loc = (row, col)

                            if action == 0:
                                new_row = min(row + 1, max_row)
                                if new_row == row and new_row == max_row:
                                    reward = self.reward_space[0]
                            elif action == 1:
                                new_row = max(row - 1, 0)
                                if new_row == row and new_row == 0:
                                    reward = self.reward_space[0]
                            if action == 2:
                                if self.map[1+row][2*col+2] == b":":
                                    new_col = min(col + 1, max_col)
                                else:
                                    reward = self.reward_space[0]
                            elif action == 3:
                                if self.map[1+row][2*col] == b":":
                                    new_col = max(col - 1, 0)
                                else:
                                    reward = self.reward_space[0]
                            elif action == 4:
                                if pass_idx < nlocs and taxi_loc == self.locs[pass_idx]:
                                    new_pass_idx = nlocs
                                else:
                                    reward = self.reward_space[0]
                            elif action == 5:
                                if (taxi_loc == locs[dest_idx]) and pass_idx == nlocs:
                                    new_pass_idx = dest_idx
                                    done = True
                                    reward = self.reward_space[2]
                                elif (taxi_loc in self.locs) and pass_idx == nlocs:
                                    new_pass_idx = self.locs.index(taxi_loc)
                                else:
                                    reward = self.reward_space[0]
                            else:
                                pass
                            new_state = (
                                new_row, new_col, new_pass_idx, dest_idx
                            )
                            self.P[state][action].append((1.0, new_state, reward, done))

        self.init_state_distrib /= self.init_state_distrib.sum()
        self.observation_space  = spaces.Discrete(num_states)

    def step(self, action):
        transitions = self.P[self.obs][action]
        i = categorical_sample([t[0] for t in transitions], self.np_random)
        p, s, r, done = transitions[i]

        # !
        # if self.obs == s:
        #     r = self.reward_space[0]

        self.obs = s
        self.reward = r
        self.action = action
        self.t += 1

        return s, r, done, (self.t >= self.episode_length), None

    def decode(self, i):
        return self.decoder[i]

    def reset(self):
        s0 = categorical_sample(self.init_state_distrib, self.np_random)
        self.obs = self.decode(s0)
        self.reward = self.reward_space[1]
        self.action = None
        self.t = 0
        return self.obs, None

    def action_text(self, action):
        return action_text[action]

    def obs_text(self, obs):
        trow, tcol, pass_idx, dest_idx = obs

        map = copy.deepcopy(self.map)
        dest_x, dest_y = self.locs[dest_idx]
        map[dest_x + 1][dest_y*2 + 1] = "D"
        if pass_idx < self.nlocs:
            pass_x, pass_y = self.locs[pass_idx]
            map[pass_x + 1][pass_y*2 + 1] = "P"
            map[trow+1][tcol*2 + 1] = "T"
        else:
            pass_x, pass_y = trow, tcol
            map[pass_x+1][pass_y*2 + 1] = "C"

        out_ = "\n"
        for i in range(map.shape[0]):
            out_ += "".join(z.decode('utf-8') for z in map[i]) + "\n"

        return out_


    def render(self):
        pass