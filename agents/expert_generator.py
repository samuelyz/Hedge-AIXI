
import copy
import numpy as np
from multiprocessing import Pool
from attrdict import AttrDict
from sklearn.ensemble import RandomForestClassifier

from agents.phi_aixi_agent import PhiAgent
from abstraction.abstraction import Abstraction

def feature_update_percept(feature, obs, reward, info_ = None):
    feature.update_percept(obs, reward, info_)

def feature_update_action(feature, action, info_ = None):
    feature.update_action(action, info_)

class ExpertGenerator:

    def __init__(self, cfg) -> None:

        self.features       = copy.deepcopy(cfg.predicates)
        self.n_features     = len(self.features)
        self.n_samples      = cfg.get("n_samples", 1000)
        self.model_size     = cfg.get("model_size", 16)
        self.seed           = cfg.get("seed", 123)
        self.n_trees        = cfg.get("n_trees", 200)
        self.min_split      = cfg.get("min_split", 0.01)
        self.expert_cfg     = cfg.expert_cfg

        self.prev_state     = [0 for i in range(len(self.features))]
        self.next_state     = None
        self.X              = []
        self.Y              = []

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

        self.next_state = [f.evaluate() for f in self.features]

    def update(self, reward):
        self.X.append(self.prev_state)
        self.Y.append(reward)
        self.prev_state = self.next_state

    def initialise(self, K):
        return self.generate_models(K)
 
    def generate_models(self, n):

        clf_ = RandomForestClassifier(random_state = self.seed,
                                      n_estimators = self.n_trees,
                                      min_samples_split = self.min_split,
                                      criterion = "entropy")

        clf_.fit(self.X, self.Y)
        w = clf_.feature_importances_ / np.sum(clf_.feature_importances_)

        models = []

        for i in range(n):
            sample_ = np.random.choice(range(self.n_features),
                                       size=self.model_size,
                                       p=w, 
                                       replace=False)

            preds = [copy.deepcopy(self.features[x]) for x in sample_]
            print("Preds:")
            sample_ = sorted(sample_, reverse=True)
            print(sample_)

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