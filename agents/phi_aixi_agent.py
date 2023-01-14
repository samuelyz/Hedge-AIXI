import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import util

from util import __DEBUG__
from agents.agent import PhiAgent
from cy_aixi.MC_AIXI_CTW_Cy import *

__SUB_DEBUG__ = True

class PhiAIXI(PhiAgent):
    """
    Phi-AIXI agent.

    Reward encoding:
    - MCTS learns to predict the enumeration encoding of reward_set i.e. k for k,v in enumerate(reward_set)
    - reward_set is discrete encoding of [min_reward, max_reward].
    - aggregate indicates whether the range [min_reward, max_reward] requires encode_reward() to aggregate rewards together or not.
    """
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.id              = cfg.id
        self.reward_symbols  = None
        self.action_len      = int(np.ceil(np.log2(self.num_actions)))
        self.state_len       = self.Abstraction.state_length()
        self.min_reward      = cfg.min_reward
        self.max_reward      = cfg.max_reward
        self.reward_set      = cfg.reward_set
        self.aggregate       = cfg.aggregate
        self.reward_len      = int(np.ceil(np.log2(len(self.reward_set))))
        self.reward_map      = {v:k for k,v in enumerate(self.reward_set)}

        self.Q_t             = np.zeros(self.num_actions)
        self.visit_t         = np.zeros(self.num_actions)
        self.information     = ""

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

        # NOTE: max_reward here is not used in cpp
        self.model = MC_AIXI_PCTW(self.id,
                                  self.reward_set,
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
        if self.aggregate:
            bracket = (self.max_reward - self.min_reward + 1) / np.power(2, self.reward_len)
            r_encoding = int((reward - self.min_reward) / bracket)
        else:
            r_encoding = self.reward_map[reward]
        return util.encode(r_encoding, self.reward_len)    


    def get_state(self, action, obs, reward, info_ = None):
        if action != None:
            self.Abstraction.update_action(action)
        self.Abstraction.update_percept(obs, reward, info_)
        return self.Abstraction.get_state()


    def model_update(self, state, action, next_state, reward):
        reward_symbols = self.encode_reward(reward)
        action_symbols = util.encode(action, self.action_len)

        self.model.updateContext(state + action_symbols)
        self.model.update(next_state + reward_symbols)

        # if reward == 100:
        #     print(len(state, len(reward_symbols)))
        #     print(state, reward_symbols)
        #     input("c..")

        self.total_reward += reward
        self.age          += 1 


    def search(self, state):
        # ?
        # self.model.updateContext(state) 
        self.model.search(state, self.n_threads, 0)


    def policy(self, state):
        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True

            self.Q_t = np.zeros(self.num_actions)
            self.visit_t = np.zeros(self.num_actions)

        else:
            action = self.model.search(state, self.n_threads, 0)
            self.explored = False

            self.Q_t = np.array(self.getQ(state))
            self.visit_t = np.array(self.getVisitCounts())

        with np.printoptions(precision=2, suppress=True):
            msg = f"Q               = {self.Q_t}\n" + \
                  f"Visits          = {self.visit_t}\n"
                #   f"state           = {state}\n" + \
            self.information = msg

        self.explore_rate = max(self.explore_rate * self.explore_decay, self.base_rate)

        return action


    def predict(self, state, action, next_state, reward):
        reward_symbols = self.encode_reward(reward)
        action_symbols = util.encode(action, self.action_len)

        # Set the context.
        self.model.updateContext(state + action_symbols)
        p = self.model.predict(next_state + reward_symbols)
        return p[0] * p[1]


    def getQ(self, state):
        return self.model.allQ(state)

    def getVisitCounts(self):
        return self.model.visitCounts()

    def getFoundNode(self):
        return self.model.foundNode()

    def info(self):
        return self.information


    def reset(self):
        self.Abstraction.reset()


    def free_memory(self):
        self.model.freeMemory()