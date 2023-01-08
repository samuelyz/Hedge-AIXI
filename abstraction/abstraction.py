import os
import sys
import numpy as np

import util
# from abstraction.predicate import *

PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

class Abstraction:

    def __init__(self,cfg):
        self.actions                = cfg.actions
        self.num_actions            = len(self.actions)
        self.state                  = None
        self.predicates             = cfg.predicates

    def update_percept(self, obs, reward, info_ = None):
        for p in self.predicates:
            p.update_percept(obs, reward, info_)

    def update_action(self, action, info_ = None):
        for p in self.predicates:
            p.update_action(action)

    def get_state(self):
        state = [x.evaluate() for x in self.predicates]
        return state

    def state_length(self):
        return len(self.predicates)

    def reset(self):
        for p in self.predicates:
            p.reset()


