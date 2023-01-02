import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from agents.u_tree.u_tree import UTree
from cy.MC_AIXI_CTW_Cy import *
import util

ACTION_UPDATE = 0
PERCEPT_UPDATE = 1


class PhiAgent:

    def __init__(self, cfg) -> None:
        self.rng = np.random.default_rng(cfg.seed)

        # Performance variables
        self.model          = None
        self.Abstraction    = cfg.Abstraction # Abstraction module
        self.explore_rate   = cfg.explore_rate
        self.total_reward   = 0
        self.last_update    = PERCEPT_UPDATE

        self.observation    = None
        self.reward         = None
        self.action         = None
        self.state          = None
        self.reward_symbols = None

        # OLD - check necessity
        self.reward_map     = {v:k for k, v in enumerate(cfg.rewards)}
        self.num_actions    = cfg.action_count() # From environment
        self.state_len      = self.Abstraction.state_length()
        self.reward_len     = int(np.ceil(np.log2(len(self.reward_map))))
        self.action_len     = int(np.ceil(np.log2(self.num_actions)))

        self.prev_state     = list(np.random.randint(2, size=(self.state_len)))

    def encode_reward(self, reward):
        pass
    
    def update_action(self, a_enum):
        pass

    def update_percept(self, obs, reward, info_ = None):
        pass

    def model_update(self):
        pass

    def policy(self):
        pass

    def random_action(self):
        a = self.rng.integers(0, self.num_actions)
        return a

    def percept_probability(self):
        pass


class PhiAIXI(PhiAgent):
    """
    Phi-AIXI agent.
    """
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        # MCTS Parameters
        self.horizon        = cfg.horizon
        self.discount       = cfg.discount
        self.use_discount   = cfg.use_discount
        self.explore_bias   = cfg.explore_bias
        self.mc_sims        = cfg.mc_sims
        self.n_threads      = cfg.n_threads

        # TODO remove 
        self.model = init_Cy_AIXI([x for x in range(self.num_actions)],
                                  cfg.rewards,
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
        r_encoding = self.reward_map[reward]
        return util.encode(r_encoding, self.reward_len)

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs
        self.reward = reward

        reward_symbols = self.encode_reward(reward)
        self.Abstraction.update_percept((obs, reward, info_))
        self.Abstraction.generate_actions((obs, reward, info_))

        self.prev_state     = self.state
        self.state          = self.Abstraction.get_state()
        self.reward_symbols = reward_symbols
        self.total_reward  += reward
        self.last_update    = PERCEPT_UPDATE

    def update_action(self, a_enum):
        assert self.last_update == PERCEPT_UPDATE

        self.action_symbols = util.encode(a_enum, self.action_len)
        action = self.Abstraction.get_action(a_enum)
        self.Abstraction.update_action(action)
        self.last_update = ACTION_UPDATE

    def model_update(self):
        assert self.last_update == ACTION_UPDATE

        context = self.prev_state + self.action_symbols
        percept = self.state + self.reward_symbols

        self.model.updateContext(context)
        self.model.updat(percept)
        self.age += 1

    def policy(self):
        # Assertion required to ensure state is computed.
        assert self.last_update == PERCEPT_UPDATE

        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True
        else:
            action = self.model.search(self.state, self.n_threads, 0)
            self.explored = False

        self.explore_rate = max(self.explore_rate * self.explore_decay, self.base_rate)
        return action

    def percept_probability(self):
        percept = self.state + self.reward_symbols
        return self.model.predict(percept)


class HedgePhiAIXI:
    """
    Hedge-Phi-AIXI agent.
    """



class Phi_UTree(PhiAgent):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        eval_method = cfg.eval_method
        discount = cfg.discount
        nsplits = self.state_len
    
        self.model = UTree(eval_method, nsplits, discount)

    def encode_reward(self, reward):
        return reward

    def update_percept(self, obs, reward, info_ = None):
        assert self.last_update == ACTION_UPDATE

        self.Abstraction.update_percept((obs, reward, info_))
        self.Abstraction.generate_actions((obs, reward, info_))

        self.state  = self.Abstraction.get_state()
        self.reward = reward
        self.total_reward += reward

        self.last_update = PERCEPT_UPDATE


    def update_action(self, a_enum):
        assert self.last_update == PERCEPT_UPDATE
        action = self.Abstraction.get_action(a_enum)
        self.Abstraction.update_action(action)

        self.action = a_enum

        self.last_update = ACTION_UPDATE

        return [0.0, 0.0]

    def model_update(self):
        t = self.age
        self.model.update(self.action, self.state, self.reward, t)
        self.model.sweep()

        if t > 0 and (t % 100) == 0:
            self.model.add_split()

        self.age += 1

    def policy(self):
        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True
        else:
            action = self.model.bestAction()
            self.explored = False
            if not action:
                action = self.random_action()
                self.explored = True
        self.explore_rate = max(self.explore_rate * self.explore_decay, self.base_rate)
        return action

        