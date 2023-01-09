import numpy as np

from abstraction.predicates import Predicate, GreaterThan
from environments.stop_heist import oArrival


class HeistProbabilityEstimator():
    def __init__(self, p, decay) -> None:
        self.p      = p
        self.decay  = decay
        self.prob_estimate = 0.0

    def update_percept(self, obs, reward, info_=None):
        self.prob_estimate += self.decay

        if obs == oArrival:
            self.prob_estimate = min(self.prob_estimate + self.p, 1.0)

    def update_action(self, action, info_ = None):
        pass

    def evaluate(self):
        return self.prob_estimate

    def reset(self):
        self.prob_estimate = 0.0


class SuffixObsCount():
    def __init__(self, obs, N) -> None:
        self.obs    = obs
        self.N      = N
        self.buffer = []

    def update_percept(self, obs, reward, info_ = None):
        self.buffer.append(obs)
        if len(self.buffer) > self.N:
            self.buffer.pop(0)

    def update_action(self, action, info_ = None):
        pass

    def evaluate(self):
        return np.sum(np.array(self.buffer) == self.obs).astype(int)

    def reset(self):
        self.buffer = []


class ObservationCount():

    def __init__(self, obs) -> None:
        self.obs = obs
        self.count = 0

    def update_percept(self, obs, reward, info_ = None):
        if obs == self.obs:
            self.count += 1

    def update_action(self, action, info_ = None):
        pass

    def evaluate(self):
        return self.count

    def reset(self):
        self.count = 0




