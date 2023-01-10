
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

    def update(self):
        self.X.append(self.prev_state)
        self.Y.append(self.reward)

        print(f"{self.prev_state[3:]} -> {self.reward}")

    def initialise(self, K):
        return {k:v for k, v in enumerate(self.generate_models(K))}
 
    def generate_models(self, n):
        if len(self.X) == 0:
            features = self.feature_holder.features
            models = []
            for i in range(n):
                indices = np.random.choice(range(len(features)),
                                           size = self.model_size,
                                           replace = False)
                preds = [features[x] for x in indices]

                abs_cfg                   = AttrDict({"predicates": copy.deepcopy(preds)})
                expert_cfg                = copy.deepcopy(self.expert_cfg)
                expert_cfg["seed"]        = self.seed
                expert_cfg["Abstraction"] = Abstraction(abs_cfg)

                models.append(PhiAIXI(expert_cfg))

            return models

        else:
            clf_ = RandomForestClassifier(random_state = self.seed,
                                        n_estimators = self.n_trees,
                                        # min_samples_split = self.min_split,
                                        max_depth=4,
                                        criterion = "entropy")

            clf_.fit(self.X, self.Y)
            w = clf_.feature_importances_ / np.sum(clf_.feature_importances_)

            feature_weights = []
            features = self.feature_holder.features
            for i in range(len(features)):
                feature_weights.append((features[i], w[i]))

            if __SUB_DEBUG__:
                fw = sorted(feature_weights, key=lambda x:x[1], reverse=True)
                for f in fw:
                    print(f)
                input("eg..")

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

                abs_cfg                   = AttrDict({"predicates": preds})
                expert_cfg                = copy.deepcopy(self.expert_cfg)
                expert_cfg["seed"]        = self.seed
                expert_cfg["Abstraction"] = Abstraction(abs_cfg)

                models.append(PhiAIXI(expert_cfg))

            self.clear()

            return models

    def clear(self):
        if len(self.X) >= self.n_samples:
            self.X = []
            self.Y = []


def initialize_expert_generator(ExpGenerator, env, gen_cfg, random_ = False):
    if random_:
        return ExpGenerator
    else:
        p_obs = None
        p_reward = None
        obs, info_ = env.reset()
        ExpGenerator.get_state(None, obs, 0, info_)
        for t in range(1, gen_cfg.n_samples):
            action = np.random.choice(env.num_actions)
            obs, reward, done, trunc, _ = env.step(action)
            ExpGenerator.get_state(action, obs, reward, info_)
            ExpGenerator.update()

            print(f"[{p_obs}, {p_reward}], {action}    -> {reward}, {obs}")
            input("c..")

            p_obs = obs
            p_reward = reward

    return ExpGenerator