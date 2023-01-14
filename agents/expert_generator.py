
import sys
import copy
import numpy as np
from multiprocessing import Pool
from attrdict import AttrDict
from sklearn.ensemble import RandomForestClassifier


from agents.phi_aixi_agent import PhiAIXI
from abstraction.abstraction import Abstraction
from abstraction.predicates import *
from abstraction.rps_predicates import *

def feature_update_percept(feature, obs, reward, info_ = None):
    feature.update_percept(obs, reward, info_)

def feature_update_action(feature, action, info_ = None):
    feature.update_action(action, info_)


__SUB_DEBUG__ = True


class FeatureHolder:

    def __init__(self, cfg) -> None:
        self.features       = copy.deepcopy(cfg.predicates)
        self.n_features     = len(self.features)

    def update_percept(self, obs, reward, info_ = None):
        for feature in self.features:
            feature.update_percept(obs, reward, info_)

    def update_action(self, action, info_ = None):
        for feature in self.features:
            feature.update_action(action, info_)

    def get_state(self, action, obs, reward, info_ = None):
        if action != None:
            self.update_action(action)
        self.update_percept(obs, reward, info_)
        return [f.evaluate() for f in self.features]


class Generator:
    
    def __init__(self, cfg) -> None:
        self.predicates     = cfg.predicates
        self.expert_cfg     = cfg.expert_cfg
        self.num_features   = len(self.predicates)
        self.model_size     = cfg.model_size
        self.useful_set     = cfg.num_useful
        self.pretrain       = cfg.pretrain
        self.counter        = 0

        self.next_model     = None
        self.prev_state     = None
        self.next_state     = None
        self.reward         = None
        self.action         = None

    def initialise(self, K):
        models = {k:v for k, v in enumerate(self.generate_models(K))}
        self.next_model = self.generate_models(1)[0]
        return models

    def get_state(self, action, obs, reward, info_ = None):
        if self.pretrain:
            if action != None:
                M = len(self.next_model.Abstraction.predicates)
                self.next_state = [0 for i in range(M)]

            state = self.next_model.get_state(action, obs, reward)
            self.prev_state = self.next_state
            self.action     = action
            self.reward     = reward
            self.next_state = state
            return state 

    def update(self):
        if self.pretrain:
            assert(self.action != None)
            assert(len(self.prev_state) == len(self.next_model.Abstraction.predicates)), f"{len(self.prev_state)}, {len(self.next_model.Abstraction.predicates)}"
            self.next_model.model_update(self.prev_state, self.action, self.next_state, self.reward)


    def get_expert(self):
        assert(self.next_model != None)
        model = self.next_model
        self.next_model = self.generate_models(1)[0]
        model.age = 0
        return model

    def generate_models(self, n):
        pass



class SampleGenerator(Generator):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.predicates     = cfg.predicates
        self.expert_cfg     = cfg.expert_cfg
        self.num_features   = len(self.predicates)
        self.useful_set     = cfg.num_useful
        self.p1             = [0.7, 0.15, 0.1, 0.05, 0] # [0.15, 0.39, 0.3, 0.15, 0.01]
        self.p2             = [0.05, 0.35, 0.3, 0.2, 0.1]
        self.dists          = [q for q in np.arange(0.2, 1.1, 0.2)]
        self.pretrain       = cfg.pretrain

        self.next_model     = None
        self.prev_state     = None
        self.next_state     = [0 for i in range(len(cfg.predicates))]
        self.reward         = None
        self.action         = None


    def generate_models(self, n):
        models = []

        if self.counter < 20: # 5:
            w = self.p1
        else:
            w = self.p2

        for i in range(n):
            k = np.random.choice(range(len(self.dists)), p=w)
            q = self.dists[k]
            U = int(self.useful_set * q)
            useful_ = np.random.choice(range(self.useful_set), size = U, replace=False)
            remain_ = np.random.choice(range(self.useful_set, self.num_features), size=(self.useful_set - U), replace=False)
            preds = copy.deepcopy([self.predicates[x] for x in useful_] + [self.predicates[x] for x in remain_])
            abs_cfg                   = AttrDict({"predicates": preds})
            expert_cfg                = copy.deepcopy(self.expert_cfg)
            expert_cfg["seed"]        = 123
            expert_cfg["Abstraction"] = Abstraction(abs_cfg)

            models.append(PhiAIXI(expert_cfg))

            self.counter += 1

        return models
        

class SEIR_Sample_Generator(Generator):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.splits = [20, 32]

    def generate_models(self, n):
        models = []
        for i in range(n):
            n1 = int(self.num_features * 0.4)
            t1 = np.random.choice(range(self.splits[0]), size=n1, replace=False)
            t2 = np.random.choice(range(self.splits[0], self.splits[1]), size=n1, replace=False)
            n2 = self.num_features - n1
            t3 = np.random.choice(range(self.splits[1], self.splits[2]), size=n2, replace=False)

            preds = [self.predicates[x] for x in t1+t2+t3]
            # print("here")
            # for p in preds:
            #     print(p)
            # input("c..")
            abs_cfg                   = AttrDict({"predicates": preds})
            expert_cfg                = copy.deepcopy(self.expert_cfg)
            expert_cfg["seed"]        = 123
            expert_cfg["Abstraction"] = Abstraction(abs_cfg)

            models.append(PhiAIXI(expert_cfg))
            
            self.counter += 1

        return models

class ScheduledGenerator(Generator):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.p              = cfg.p
        self.increment      = cfg.increment
        self.ordered        = cfg.ordered
        self.pretrain       = cfg.pretrain


    def generate_models(self, n):
        models = []
        for i in range(n):
            U = max(1, int(self.model_size * self.p))
            if self.ordered:
                useful_preds = list(range(self.useful_set))
                useful_ = useful_preds[:U]  # np.random.choice(range(self.useful_set), size=U, replace=False)
            else:
                useful_ = np.random.choice(range(self.useful_set), size=U, replace=False)
            remain_ = np.random.choice(range(self.useful_set, self.num_features), size=(self.useful_set - U), replace=False)

            preds = copy.deepcopy([self.predicates[x] for x in useful_] + [self.predicates[x] for x in remain_])
            abs_cfg                   = AttrDict({"predicates": preds})
            expert_cfg                = copy.deepcopy(self.expert_cfg)
            expert_cfg["seed"]        = 123
            expert_cfg["Abstraction"] = Abstraction(abs_cfg)
            expert_cfg["id"]          = self.counter

            models.append(PhiAIXI(expert_cfg))

            self.counter += 1

        self.p = min(self.p + self.increment, 1.0)

        return models

class DelayedGenerator(Generator):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.p              = cfg.p
        self.increment      = cfg.increment
        self.ordered        = cfg.ordered
        self.pretrain       = cfg.pretrain

    
    def generate_models(self, n):
        models = []
        for i in range(n):
            U = max(1, int(self.model_size * self.p))
            if self.ordered:
                useful_preds = list(range(self.useful_set))
                useful_ = useful_preds[:U]
            else:
                useful_ = np.random.choice(range(self.useful_set), size=U, replace=False)
            remain_ = np.random.choice(range(self.useful_set, self.num_features), size=(self.model_size - U), replace=False)

            preds = copy.deepcopy([self.predicates[x] for x in useful_] + [self.predicates[x] for x in remain_])
            abs_cfg                   = AttrDict({"predicates": preds})
            expert_cfg                = copy.deepcopy(self.expert_cfg)
            expert_cfg["seed"]        = 123
            expert_cfg["Abstraction"] = Abstraction(abs_cfg)
            expert_cfg["id"]          = self.counter

            models.append(PhiAIXI(expert_cfg))

            self.counter += 1

        if self.counter > 10:
            self.p = min(self.p + self.increment, 1.0)

        return models


class EpidemicGenerator(Generator):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self.p              = cfg.p
        self.increment      = cfg.increment
        self.ordered        = cfg.ordered
        self.pretrain       = cfg.pretrain
        self.m1             = cfg.m1
        self.m2             = cfg.m2

    def generate_models(self, n):
        models = []
        for i in range(n):
            P = [self.m1 * self.p, self.m2 * self.p, (self.useful_set-self.m1-self.m2) * self.p]

            useful_ = []
            useful_ += list(np.random.choice(range(self.m1), size = int(P[0]), replace = False))
            useful_ += list(np.random.choice(range(self.m1, self.m1 + self.m2), size = int(P[1]), replace = False))
            useful_ += list(np.random.choice(range(self.m1 + self.m2, self.useful_set), size = int(P[2]), replace = False))
            remain_ = np.random.choice(range(self.useful_set, self.num_features), size=(self.model_size - len(useful_)), replace=False)

            preds = copy.deepcopy([self.predicates[x] for x in useful_] + [self.predicates[x] for x in remain_])
            abs_cfg                   = AttrDict({"predicates": preds})
            expert_cfg                = copy.deepcopy(self.expert_cfg)
            expert_cfg["seed"]        = 123
            expert_cfg["Abstraction"] = Abstraction(abs_cfg)
            expert_cfg["id"]          = self.counter

            models.append(PhiAIXI(expert_cfg))

            self.counter += 1

        if self.counter > 10:
            self.p = min(self.p + self.increment, 1.0)

        return models