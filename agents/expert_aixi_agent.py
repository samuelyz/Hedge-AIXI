import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from multiprocessing import Pool

import numpy as np
import util
from util import exp_normalize, __DEBUG__
from agents.agent import Agent
from datetime import datetime

__INFO__ = False


def perform_search(agent, i, state):
    agent.models[i].search(state)


class HedgeAIXI(Agent):
    """
    Class that implements the Specialist Aggregation algorithm over Phi-AIXI models
    """
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        # SpecialistHedge Params
        self.model_generator    = cfg.model_generator
        self.n_models           = cfg.get('n_models', 6)
        self.eta                = cfg.get('eta', 1)
        self.update_t           = cfg.get('update_t', 1000)

        self.explore_rate       = cfg.explore_rate
        self.explore_decay      = cfg.explore_decay
        self.base_rate          = cfg.base_rate

        self.LL_t               = 0.0 # log learner loss

        # Setup
        self.models             = self.model_generator.initialise(self.n_models) #dict type

        self.M                  = len(self.models)
        self.log_weights        = np.zeros(self.M)
        self.p_t                = np.zeros(self.M)

        self.obs                = None
        self.reward             = None
        self.Q_t                = np.zeros((self.M, self.num_actions))
        self.visit_t            = np.zeros((self.M, self.num_actions))
        self.found_t            = np.zeros((self.M, self.num_actions))
        self.bQ_t               = np.zeros(self.num_actions)

        self.consecutive        = 0

        self.information        = ""

    def get_state(self, action, obs, reward, info_ = None):
        # Update predicates in model generator.
        self.model_generator.get_state(action, obs, reward, info_)

        # Get state from each expert.
        states = [self.models[i].get_state(action, obs, reward, info_) for i in range(self.M)]
        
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

        with np.printoptions(precision=2, suppress=True):
            
            k = np.argmax(self.log_weights)

            Q_msg = f"Q               = {self.Q_t[k]}\n" + \
                    f"Visits          = {self.visit_t[k]}\n" + \
                    f"found           = {self.found_t[k]}\n"

            # for i in range(1, self.M):
            #     Q_msg += f"                  {self.Q_t[i]}\n"

            msg = f"expert ages     = {[self.models[i].age for i in range(self.M)]}\n" + \
                  f"weights         = {exp_normalize(self.log_weights)}\n" + \
                  Q_msg + \
                  f"bayes Q         = {self.bQ_t}\n" + \
                  f"pred prob       = {p}\n" + \
                  f"loss            = {l_t}\n" + \
                  f"bayes prob      = {bayes_p:.2f}\n"
                #   f"log weights     = {self.log_weights}\n" + \
                #   f"-eta*log L_t    = {-self.eta * self.LL_t:.2f}\n"
            self.information = msg

        # Activate/Deactivate experts
        if self.age > 0 and (self.age % self.update_t) == 0:
            k = np.argmin(self.log_weights)
            # Free memory
            del self.models[k]
            
            # Update with new model
            self.models[k] = self.model_generator.get_expert()
            s = self.models[k].get_state(None, self.obs, self.reward)
            next_state[k] = s
            self.log_weights[k] = - self.eta * self.LL_t

            if __INFO__:
                print(f"New Model {k}:")
                for pred in self.models[k].Abstraction.predicates:
                    print(pred)
                input("c..")


        for i in range(self.M):
            self.models[i].model_update(state[i], action, next_state[i], reward)

        self.model_generator.update()

        self.total_reward += reward
        self.age += 1

        return next_state
        
    def policy(self, state):
        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True

            self.Q_t = np.zeros((self.M, self.num_actions))
            self.visit_t = np.zeros((self.M, self.num_actions))
            self.found_t = np.zeros((self.M, self.num_actions))
            self.bQ_t = np.zeros(self.num_actions)

        else:
            self.explored = False
            # Perform MCTS
            for i in range(self.M):
                m = self.models[i]
                m.search(state[i])


            # Get Q(s, .) for each model
            Q = np.array([self.models[i].getQ(state[i]) for i in range(self.M)])
            visits = np.array([self.models[i].getVisitCounts() for i in range(self.M)])
            found_ = np.array([self.models[i].getFoundNode() for i in range(self.M)])
            if __DEBUG__:
                with np.printoptions(precision=2):
                    print("Q values:")
                    for i in range(len(Q)):
                        print(Q[i])
                input("q..")

            assert(Q.shape == (self.M, self.num_actions)), f"{Q.shape} vs. {((self.M, self.num_actions))}"
            
            # Formulate mixture Q function and pick best.
            bayes_Q      = exp_normalize(self.log_weights).dot(Q)
            self.Q_t     = Q
            self.visit_t = visits
            self.found_t = found_
            self.bQ_t    = bayes_Q

            if __DEBUG__:
                with np.printoptions(precision=2):
                    print(f"BayesQ: {bayes_Q}")
                input("bq..")
            action = np.argmax(bayes_Q)

        self.explore_rate = max(self.explore_rate * self.explore_decay, self.base_rate)

        if self.consecutive > 0:
            action = np.random.choice([5,6,7,8])
            self.consecutive -= 1
        else:
            if np.random.random() < 0.05:
                self.consecutive = 10
                # print("Consecutive started")
                # input("c..")
            action = action = self.random_action()
        return action

    def predict(self, state, action, next_state, reward):
        p = []
        for i in range(self.M):
            p += [self.models[i].predict(state[i], action, next_state[i], reward)]
        p = np.array(p)

        return exp_normalize(self.log_weights).dot(p)

    def compute_loss(self, aP):
        return -np.log(aP)

    def info(self):
        return self.information

    def get_expert_ages(self):
        return [self.models[i].age for i in range(self.M)]

    def get_weights(self):
        return exp_normalize(self.log_weights)

    def best_expert_age(self):
        k = np.argmax(self.log_weights)
        return self.models[k].age

# TODO: MarkovHedgePhiAIXI for non-stationary environments.
class MarkovHedgeAIXI(Agent):
    pass


