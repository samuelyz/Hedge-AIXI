import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np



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
        self.prev_state     = None

    def encode_reward(self, reward):
        return reward
    
    def decode_action(self, action):
        pass

    def get_state(self, action, obs, reward, info_ = None):
        pass

    def model_update(self, action, state, reward):
        pass

    def policy(self, state):
        pass

    def random_action(self):
        a = self.rng.integers(0, self.num_actions)
        return a

    def percept_probability(self, action, state, reward):
        pass

    def reset(self):
        pass

    def info(self):
        pass

    def mean_reward(self):
        return self.total_reward / self.age

class PhiAgent(Agent):
    """
    Phi agents maintain an Abstraction module responsible for converting external
    information to and from the agent's internal representation.
    """

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        # Performance variables
        self.model           = None
        self.Abstraction     = cfg.Abstraction # Abstraction module


    def decode_action(self, action):
        return self.Abstraction.get_action(action)


    def reset(self):
        self.explored       = False
        self.Abstraction.reset()


    