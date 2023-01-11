from abstraction.predicates import Predicate
import sympy

class IsPrime(Predicate):

    def __init__(self) -> None:
        self.count = 0

    def update_action(self, action, info_=None):
        self.count += 1

    def evaluate(self):
        if sympy.isprime(self.count):
            return 1
        return 0
    
    def reset(self):
        self.count = 0


class IsMultiple(Predicate):

    def __init__(self, N) -> None:
        self.N = N
        self.count = 0

    def update_action(self, action, info_=None):
        self.count += 1
        
    def evaluate(self):
        if (self.count % self.N) == 0:
            return 1
        else:
            return 0

    def __repr__(self) -> str:
        return f"IsMultiple({self.N})"
