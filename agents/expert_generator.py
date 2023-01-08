
import copy

from attrdict import AttrDict

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from agents.phi_aixi_agent import PhiAgent

class ExpertGenerator:

    def __init__(self, cfg) -> None:

        self.features       = cfg.predicates
        self.n_features     = len(self.features)
        self.X              = []
        self.Y              = []
        self.n_samples      = cfg.get("n_samples", 1000)
        self.model_size     = cfg.get("model_size", 16)
        self.seed           = cfg.get("seed", 123)
        self.n_trees        = cfg.get("n_trees", 200)
        self.min_split      = cfg.get("min_split", 0.01)
        self.abs_class      = cfg.abstraction_class
        self.abs_cfg        = cfg.abstraction_cfg
        self.model_cfg      = cfg.model_cfg
        self.actions        = cfg.actions

    def update(self, x, y):
        self.X.append(x)
        self.Y.append(y)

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

            abs_cfg               = copy.deepcopy(self.abs_cfg)
            abs_cfg["predicates"] = preds
            abs_cfg["actions"]    = copy.deepcopy(self.actions)
            
            abstractor = self.abs_class(abs_cfg)

            model_cfg                = copy.deepcopy(self.model_cfg)
            model_cfg["seed"]        = self.seed
            model_cfg["num_actions"] = len(self.actions)
            model_cfg["Abstraction"] = abstractor

            models.append(PhiAgent(model_cfg))

        return models
