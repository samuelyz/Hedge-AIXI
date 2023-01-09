import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import util

from agents.agent import PhiAgent
from cy_aixi.MC_AIXI_CTW_Cy import *


class PhiAIXI(PhiAgent):
    """
    Phi-AIXI agent.
    """
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        self.reward_symbols  = None
        self.action_len      = int(np.ceil(np.log2(self.num_actions)))
        self.state_len       = self.Abstraction.state_length()
        self.reward_len      = cfg.reward_bits
        self.min_reward      = cfg.min_reward
        self.max_reward      = cfg.max_reward
        self.prev_state      = list(np.random.randint(2, size=(self.state_len)))

        # MCTS Parameters
        self.horizon         = cfg.horizon
        self.discount        = cfg.discount
        self.use_discount    = cfg.use_discount
        self.explore_rate    = cfg.explore_rate
        self.explore_decay   = cfg.explore_decay
        self.base_rate       = cfg.base_rate
        self.explore_bias    = cfg.explore_bias
        self.mc_sims         = cfg.mc_sims
        self.n_threads       = cfg.n_threads

        # Model

        # NOTE: max_reward here is not used in cpp
        self.model = MC_AIXI_PCTW([x for x in range(np.power(2, self.reward_len))],
                                  cfg.n_threads,
                                  self.horizon,
                                  self.discount,
                                  self.use_discount,
                                  self.explore_bias,
                                  self.state_len,
                                  self.action_len,
                                  self.reward_len,
                                  cfg.max_reward,
                                  self.num_actions,
                                  self.mc_sims
                                )

    def encode_reward(self, reward):
        bracket = (self.max_reward - self.min_reward + 1) / np.power(2, self.reward_len)
        r_encoding = int((reward - self.min_reward) / bracket)
        return util.encode(r_encoding, self.reward_len)

    def get_state(self, action, obs, reward, info_):
        if action != None:
            self.Abstraction.update_action(action)

        self.Abstraction.update_percept(obs, reward, info_)
        return self.Abstraction.get_state()
        
    def model_update(self, state, action, next_state, reward):
        reward_symbols = self.encode_reward(reward)
        action_symbols = util.encode(action, self.action_len)

        self.model.updateContext(state + action_symbols)
        self.model.update(next_state + reward_symbols)

        self.total_reward += reward
        self.age          += 1 

    # def model_update(self, action, state, reward):
    #     reward_symbols = self.encode_reward(reward)
    #     action_symbols = util.encode(action, self.action_len)

    #     self.model.updateContext(self.prev_state + action_symbols)
    #     self.model.update(state + reward_symbols)

    #     self.prev_state    = state
    #     self.total_reward += reward
    #     self.age          += 1

    def policy(self, state):
        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True
        else:
            action = self.model.search(state, self.n_threads, 0)
            self.explored = False

        self.explore_rate = max(self.explore_rate * self.explore_decay, self.base_rate)

        return action

    def predict(self, state, action, next_state, reward):
        reward_symbols = self.encode_reward(reward)
        action_symbols = util.encode(action, self.action_len)

        # Set the context.
        self.model.updateContext(state + action_symbols)
        return self.model.predict(next_state + reward_symbols)[0]

    # def predict(self, action, state, reward):
    #     reward_symbols = self.encode_reward(reward)
    #     action_symbols = util.encode(action, self.action_len)

    #     # Set the context.
    #     self.model.updateContext(self.prev_state + action_symbols)
    #     return self.model.predict(state + reward_symbols)[0]

    def getQ(self, state):
        return self.model.allQ(state)

    def info(self):
        return ""

    def reset(self):
        self.Abstraction.reset()

    def free_memory(self):
        self.model.freeMemory()