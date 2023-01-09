
import sys
import copy
import numpy as np
from multiprocessing import Pool
from attrdict import AttrDict
from sklearn.ensemble import RandomForestClassifier

import util
from agents.phi_aixi_agent import PhiAgent
from abstraction.abstraction import Abstraction

def feature_update_percept(feature, obs, reward, info_ = None):
    feature.update_percept(obs, reward, info_)

def feature_update_action(feature, action, info_ = None):
    feature.update_action(action, info_)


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


class ExpertGenerator:

    def __init__(self, cfg) -> None:

        self.feature_holder = FeatureHolder(cfg)
        self.n_samples      = cfg.get("n_samples", 1000)
        self.model_size     = cfg.get("model_size", 16)
        self.seed           = cfg.get("seed", 123)
        self.n_trees        = cfg.get("n_trees", 200)
        self.min_split      = cfg.get("min_split", 0.01)
        self.num_actions    = cfg.num_actions
        self.expert_cfg     = cfg.expert_cfg

        self.prev_state     = None
        self.next_state     = [0 for i in range(len(cfg.predicates))]
        self.reward         = None
        self.action         = None
        self.X              = []
        self.Y              = []


    def get_state(self, action, obs, reward, info_ = None):
        state = self.feature_holder.get_state(action, obs, reward, info_)
        self.prev_state = self.next_state
        self.action     = action
        self.reward     = reward
        self.next_state = state
        return state

    def update(self, action, reward):
        self.X.append(self.prev_state)
        self.Y.append(self.reward)
        # print(f"{self.prev_state}, {self.action} -> {self.reward}")

    def initialise(self, K):
        return self.generate_models(K)
 
    def generate_models(self, n):

        clf_ = RandomForestClassifier(random_state = self.seed,
                                      n_estimators = self.n_trees,
                                      min_samples_split = self.min_split,
                                      criterion = "entropy")

        clf_.fit(self.X, self.Y)
        w = clf_.feature_importances_ / np.sum(clf_.feature_importances_)

        feature_weights = []
        features = self.feature_holder.features
        for i in range(len(features)):
            feature_weights.append((features[i], w[i]))

        models = []

        for i in range(n):
            try:
                size_ = int(min(np.sum(w > 0), self.model_size))
                bag_ = np.random.choice(range(len(feature_weights)),
                                           size=size_,
                                           p=w,
                                           replace=False)
            except Exception as e:
                print(w)
                raise(e)

            sample_ = [feature_weights[k] for k in bag_]
            sample_ = sorted(sample_, key=lambda x:x[1], reverse=True)
            preds = [x[0] for x in sample_]
            print("Preds:")
            for x in sample_:
                print(f"{x[0]}, {x[1]:.2f}")
            input("c..")

            abs_cfg                   = AttrDict({"predicates": preds})
            expert_cfg                = copy.deepcopy(self.expert_cfg)
            expert_cfg["seed"]        = self.seed
            expert_cfg["Abstraction"] = Abstraction(abs_cfg)

            models.append(PhiAgent(expert_cfg))

        self.clear()

        return models

    def clear(self):
        self.X = []
        self.Y = []