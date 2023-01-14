import networkx as nx
import numpy as np

import util
from abstraction.predicates import Predicate
from environments.seir import *

# InfectionRate, InfectionROC, PercentActionN, ActionSequenceIndicator, MA_Reward_ROC



class InfectionRate(Predicate):

    def __init__(self, nodes, N, num_bits) -> None:
        super().__init__()
        self.nodes  = nodes
        self.n_bits = num_bits
        self.N      = N
        self.output = None
        assert(self.N < self.n_bits)

    def update_percept(self, obs, reward, info_=None):
        observation = np.array(obs).squeeze()
        A = observation[self.nodes]
        pos_ = np.sum((A == oPositive).astype(int))
        rate_ = pos_ / float(len(self.nodes)) + 0.1
        self.output = rate_

    def infectionRate(self):
        return self.output

    def evaluate(self):
        
        bracket = 1 / np.power(2, self.n_bits)
        val = int(self.output / bracket)
        code_ = util.encode(val, self.n_bits)
        return code_[self.N]

    def reset(self):
        self.output = None


class InfectionROC(Predicate):

    def __init__(self, nodes, N, T, n_bits) -> None:
        self.func       = InfectionRate(nodes, 0, 3)
        self.N          = N
        self.n_bits     = n_bits
        self.output     = 0.0
        self.range      = list(np.linspace(-0.9, 0.9, int(np.power(2, n_bits))))
        self.T          = T
        self.rates      = [0.0]

    def update_percept(self, obs, reward, info_ = None):
        self.func.update_percept(obs, reward, info_)

        if len(self.rates) > self.T:
            self.output = self.func.infectionRate() - self.rates[-self.T]
        else:
            self.output = self.func.infectionRate() - self.rates[0]

        self.rates += [self.func.infectionRate()]

    def evaluate(self):
        for i in range(len(self.range)):
            if self.output <= self.range[i]:
                break
        val = i
        code_ = util.encode(val, self.n_bits)
        return code_[self.N]

    def reset(self):
        self.output = 0.0
        self.previous = 0.0



class PercentAction(Predicate):

    def __init__(self, a, k, N) -> None:
        assert(k <= 100)
        self.a = a
        self.N = N
        self.k = k
        self.history = []
        self.n_bits = 7

    def update_action(self, action, info_=None):
        self.history.append(action)
        if (len(self.history) > self.k):
            self.history.pop(0)

    def evaluate(self):
        count_ = 0
        for a in self.history:
            count_ += int(a == self.a)
        code_ = util.encode(int(count_), self.n_bits)
        return code_[self.N]

    def reset(self):
        self.history = []


class ActionSequenceIndicator(Predicate):

    def __init__(self, action_seq) -> None:
        self.action_seq = action_seq
        self.c_index = 0
        self.output = 0

    def update_action(self, action, info_=None):
        if action == self.action_seq[self.c_index]:
            self.c_index += 1
        else:
            self.c_index = 0

        if self.c_index >= len(self.action_seq):
            self.output = 1
            self.c_index = 0
        else:
            self.output = 0

    def evaluate(self):
        return self.output

    def reset(self):
        self.c_index = 0
        self.output = 0


class MA_Reward_ROC(Predicate):

    def __init__(self, w) -> None:
        self.w = w
        self.prev_mean = 0.0
        self.n_bits = 8
        self.history = []

    def update_percept(self, obs, reward, info_=None):
        self.history.append(reward)
        if (len(self.history) > self.w * 2):
            self.history.pop(0)

    def evaluate(self):
        rewards = self.history[-self.w:]
        mean = np.sum(rewards) / len(rewards)
        if np.allclose(self.prev_mean, 0):
            pROC = 0.0
        else:
            pROC = (mean - self.prev_mean)

        self.prev_mean = mean

        if pROC > 0:
            return 1
        return 0

    def reset(self):
        self.prev_mean = 0.0
        self.history = []


