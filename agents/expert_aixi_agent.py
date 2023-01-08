import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import util
from util import exp_normalize

from agents.agent import Agent


class HedgeAIXI(Agent):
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

    def update_action(self, a_enum):
        self.action = a_enum
        for m in self.models:
            m.update_action(a_enum)

    def model_update(self):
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



