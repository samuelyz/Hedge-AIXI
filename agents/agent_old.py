import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import util

from util import exp_normalize
from agents.u_tree.u_tree import UTree
from cy_aixi.MC_AIXI_CTW_Cy import *


ACTION_UPDATE = 0
PERCEPT_UPDATE = 1


class Agent:
    
    def __init__(self, cfg) -> None:
        self.rng = np.random.default_rng(cfg.seed)

        self.num_actions    = cfg.num_actions

        self.observation    = None
        self.reward         = None
        self.action         = None
        self.state          = None
        self.total_reward   = 0
        self.age            = 0
        self.explored       = False
        self.last_update    = PERCEPT_UPDATE

    def encode_reward(self, reward):
        return reward
    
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

    def reset(self):
        self.explored       = False
        self.last_update    = PERCEPT_UPDATE

    def info(self):
        pass

    def mean_reward(self):
        return self.total_reward / self.age

class PhiAgent(Agent):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        # Performance variables
        self.model          = None
        self.Abstraction    = cfg.Abstraction # Abstraction module

    def reset(self):
        self.explored       = False
        self.last_update    = PERCEPT_UPDATE
        self.Abstraction.reset()


class PhiAIXI(PhiAgent):
    """
    Phi-AIXI agent.
    """
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        self.reward_symbols = None
        self.reward_len     = cfg.reward_bits
        self.action_len     = int(np.ceil(np.log2(self.num_actions)))
        self.state_len      = self.Abstraction.state_length()
        self.min_reward     = cfg.min_reward
        self.max_reward     = cfg.max_reward
        self.prev_state     = list(np.random.randint(2, size=(self.state_len)))

        # MCTS Parameters
        self.horizon        = cfg.horizon
        self.discount       = cfg.discount
        self.use_discount   = cfg.use_discount
        self.explore_rate   = cfg.explore_rate
        self.explore_bias   = cfg.explore_bias
        self.mc_sims        = cfg.mc_sims
        self.n_threads      = cfg.n_threads

        # TODO remove 
        self.model = init_Cy_AIXI([x for x in range(np.power(2, self.reward_len))],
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
        self.action = a_enum
        self.action_symbols = util.encode(a_enum, self.action_len)
        action = self.Abstraction.get_action(a_enum)
        self.Abstraction.update_action(action)
        self.last_update = ACTION_UPDATE

    def model_update_old(self):
        assert self.last_update == ACTION_UPDATE

        context = self.prev_state + self.action_symbols
        percept = self.state + self.reward_symbols

        self.model.updateContext(context)
        self.model.update(percept)
        self.age += 1

    def get_state(self, action, obs, reward, info_):
        if action != None:
            a = self.Abstraction.get_action(action)
            self.Abstraction.update_action(a)

        self.Abstraction.update_percept((obs, reward, info_))
        self.Abstraction.generate_actions((obs, reward, info_))

        return self.Abstraction.get_state()
        
    def model_update(self, action, state, reward):
        reward_symbols = self.encode_reward(reward)
        action_symbols = util.encode(action, self.action_len)

        self.model.updateContext(self.prev_state + action_symbols)
        self.model.update(state + reward_symbols)

        self.prev_state = state
        self.age += 1
        self.reward += reward

    def decode_action(self, a_enum):
        return self.Abstraction.get_action(a_enum)

    def policy(self):
        # Assertion required to ensure state is computed.
        # TODO: Needs to return action in env parse-able format not an enum
        assert self.last_update == PERCEPT_UPDATE

        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True
        else:
            action = self.model.search(self.state, self.n_threads, 0)
            self.explored = False

        self.explore_rate = max(self.explore_rate * self.explore_decay, self.base_rate)

        return self.decode_action(action)

    def percept_probability(self):
        percept = self.state + self.reward_symbols
        return self.model.predict(percept)[0]


class SpecialistPhiAIXI(PhiAgent):
    """
    CHECK: that the theory for GrowingHedge covers this case. It should easily.
    """
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        # Specialist Params
        self.model_generator    = cfg.model_generator
        self.n_models           = cfg.get('n_models', 10)
        self.eta                = cfg.get('eta', 1)
        self.update_t           = cfg.get('update_t', 1000)
        self.LL_t               = 0.0

        # Setup
        self.models             = self.model_generator.initialise() # DICT
        self.i_t                = 0
        self.M                  = len(self.models)
        self.log_weights        = np.zeros(self.M)

    def encode_reward(self, reward):
        pass

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs
        self.reward = reward
        for m in self.models:
            m.update_percept(obs, reward, info_)
        self.last_update == PERCEPT_UPDATE

    def update_action(self, a_enum):
        assert self.last_update == PERCEPT_UPDATE
        self.action = a_enum
        for m in self.models:
            m.update_action(a_enum)
        self.last_update == ACTION_UPDATE

    def model_update(self):
        assert self.last_update == ACTION_UPDATE

        # Update underlying experts
        for m in self.models:
            m.model_update()

        # Compute losses and update weights.
        loss = self.compute_loss()
        self.log_weights = self.log_weights + (-self.eta * loss)

        # Update overall loss with loss incurred from expert i
        self.LL_t += loss[self.x_t]
        # ? Or try updating with expected loss. Perhaps more stable?

        # Introduce new expert.
        if (self.age % self.update_t) == 0:
            new_model = self.model_generator.generate_model()

            # Worst performing model becomes 'inactive' and is replaced by new model.
            k = np.argmin(self.weights) 
            self.models[k].free_memory()
            self.models[k] = new_model
            self.log_weights[k] = -self.eta * self.LL_t

    def compute_loss(self):
        p = [m.percept_probability() for m in self.models]
        return -np.log(p)

    def policy(self):
        # Sample expert.
        self.i_t = self.rng.choice(range(self.M), p=exp_normalize(self.log_weights))

        # Perform MCTS using given model
        return self.models[self.i_t].policy()


# TODO: MarkovHedgePhiAIXI for non-stationary environments.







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

    