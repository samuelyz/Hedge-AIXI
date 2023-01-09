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
    Class that implements the Specialist Aggregation algorithm over Phi-AIXI models
    """
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        # SpecialistHedge Params
        self.model_generator    = cfg.model_generator
        self.n_models           = cfg.get('n_models', 10)
        self.eta                = cfg.get('eta', 1)
        self.update_t           = cfg.get('update_t', 1000)
        self.LL_t               = 0.0 # log learner loss

        # Setup
        self.models             = self.model_generator.initialise(self.n_models) #dict type
        self.M                  = len(self.models)
        self.log_weights        = np.zeros(self.M)
        self.p_t                = np.zeros(self.M)

        self.obs                = None
        self.reward             = None

    def get_state(self, action, obs, reward, info_ = None):
        # Update predicates in model generator.
        self.model_generator.get_state(action, obs, reward, info_)

        # Get state from each expert.
        states = [m.get_state(action, obs, reward, info_) for m in self.models]
        
        self.obs = obs
        self.reward = reward
        return states


    def model_update(self, state, action, next_state, reward):

        # Predictions
        p       = np.array([self.models[i].predict(state[i], action, next_state[i], reward) for i in range(self.M)])
        bayes_p = exp_normalize(self.log_weights).dot(p)

        # Compute losses
        l_t = self.compute_loss(p)
        L_t = self.compute_loss(bayes_p)

        # Update weights
        self.log_weights = self.log_weights + (-self.eta * l_t)
        self.LL_t = self.LL_t + L_t

        # Activate/Deactivate experts
        if self.age > 0 and (self.age % self.update_t) == 0:
            k = np.argmin(self.log_weights)
            # Free memory
            self.models[k].free_memory(); del self.models[k]
            
            # Update with new model
            self.models[k] = self.model_generator.generate_models(1)
            s = self.models[k].get_state(None, self.obs, self.reward)
            next_state[k] = s
            self.log_weights[k] = - self.eta * self.LL_t

        # Update models.
        for i in range(self.M):
            self.models[i].model_update(state[i], action, next_state[i], reward)

        self.model_generator.update(reward)

        self.total_reward += reward
        self.age += 1

        return next_state
        
    def policy(self, state):
        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True
        else:
            # Perform MCTS
            for i in range(self.M):
                m = self.models[i]
                m.search(state[i], self.n_threads, 0)

            # Get Q(s, .) for each model
            Q = np.array([self.models[i].getQ(state[i]) for i in range(self.M)])
            assert(Q.shape == (self.M, self.num_actions))
            
            # Formulate mixture Q function and pick best.
            bayes_Q = exp_normalize(self.log_weights).dot(Q)
            action = np.argmax(bayes_Q)

        return action

    def predict(self, action, state, reward):
        p = np.array([m.predict(action, state, reward) for m in self.models])
        return exp_normalize(self.log_weights).dot(p)

    def compute_loss(self, aP):
        pass




# TODO: MarkovHedgePhiAIXI for non-stationary environments.

class MarkovHedgeAIXI(Agent):
    pass


