import random
import util


class Predicate():
    
    def __init__(self) -> None:
        pass

    def update_percept(self, obs, reward, info_ = None):
        pass

    def update_action(self, action, info_ = None):
        pass

    def evaluate(self):
        pass

    def reset(self):
        pass

class DummyBit(Predicate):
    
    def __init__(self) -> None:
        super().__init__()

    def evaluate(self):
        return 0


class NoisedPredicate(Predicate):

    def __init__(self, pred, p = 0.1) -> None:
        self.pred   = pred
        self.p      = p

    def update_percept(self, obs, reward, info_ = None):
        self.pred.update_percept(obs, reward, info_)

    def update_action(self, action, info_ = None):
        self.pred.update_action(action, info_)

    def evaluate(self):
        out_ = self.pred.evaluate()
        if random.random() < self.p:
            return int(1-out_)
        return out_

    def reset(self):
        self.pred.reset()


class ActionBit(Predicate):
    def __init__(self, N, action_len) -> None:
        self.N          = N
        self.action_len = action_len
        assert(self.N < self.action_len)
        self.action     = 0

    def update_percept(self, obs, reward, info_ = None):
        pass

    def update_action(self, action, info_ = None):
        self.action = action

    def evaluate(self):
        action_encoding = util.encode(self.action, self.action_len)
        return action_encoding[self.N]

    def reset(self):
        self.action = None

    def __repr__(self) -> str:
        return f"ActionBit({self.N})"


class RandomBit(Predicate):
    
    def __init__(self, p = 0.5) -> None:
        self.p = p

    def evaluate(self):
        if random.random() < self.p:
            return 1
        return 0

    def __repr__(self) -> str:
        return f"RandomBit({self.p:.2f})"
    
class GreaterThan(Predicate):
    def __init__(self, func, p, geq = True) -> None:
        self.func = func
        self.p    = p
        self.geq  = geq

    def update_percept(self, obs, reward, info_=None):
        self.func.update_percept(obs, reward, info_)

    def update_action(self, action, info_ = None):
        self.func.update_action(action, info_)

    def evaluate(self):
        res = self.func.evaluate()
        if self.geq:
            return 1 if res >= self.p else 0
        else:
            return 0 if res >= self.p else 1

    def reset(self):
        self.func.reset()

    def __repr__(self) -> str:
        if self.geq:
            return f">=({self.p})"
        else:
            return f"<({self.p})"