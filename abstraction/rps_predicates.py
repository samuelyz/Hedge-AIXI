from abstraction.predicates import Predicate
from environments.rps import aRock, aPaper, aScissors
import util


class EqualsObs(Predicate):

    def __init__(self, Obs) -> None:
        super().__init__()
        self.Obs         = Obs         
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        return 1 if (self.observation == self.Obs) else 0

    def reset(self):
        self.reward      = None


class EqualsReward(Predicate):
    def __init__(self, R) -> None:
        self.R           = R
        self.reward      = None

    def update_percept(self, obs, reward, info_ = None):
        self.reward      = reward

    def evaluate(self):
        return 1 if (self.reward == self.R) else 0

    def reset(self):
        self.reward = None
    

class RPSAction(Predicate):
    def __init__(self, N) -> None:
        self.N = N
        self.action = None
        assert(self.N < 2)

    def update_action(self, action, info_=None):
        self.action = action

    def evaluate(self):
        code = util.encode(self.action, 2)
        return code[self.N]

    def reset(self):
        self.action = None