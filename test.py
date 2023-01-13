import pretty_errors

from environments.generate_env import generate_environment
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# def softmax(x):
#     """Compute softmax values for each sets of scores in x."""
#     e_x = np.exp(x - np.max(x))
#     return e_x / e_x.sum(axis=0) # only difference

# def get_state(preds, action, obs, reward):
#     if action != None:
#         for feature in preds:
#             feature.update_action(action)
#     for feature in preds:
#         feature.update_percept(obs, reward)

#     return [x.evaluate() for x in preds]

# env, preds, env_cfg = generate_environment("Jackpot")

# X = []
# Y = []

# p_obs = None
# p_reward = None
# obs, _ = env.reset()
# state = get_state(preds, None, obs, 0)
# for t in range(2000):
#     action = np.random.choice(range(env.num_actions))
#     obs, reward, done, trunc, _ = env.step(action)
#     next_state = get_state(preds, action, obs, reward)

#     print(f"{state} {p_obs} {p_reward} {action} -> {obs} {reward}")
#     X.append(state)
#     Y.append(reward)

#     p_obs = obs
#     p_reward = reward
#     state = next_state

# clf_ = RandomForestClassifier(random_state = 123, criterion = "entropy")

# clf_.fit(X, Y)

# w = clf_.feature_importances_ / np.sum(clf_.feature_importances_)
# P = softmax(w*20)

# w1 = sorted(w, reverse=True)
# P1 = sorted(P, reverse=True)

# with np.printoptions(precision=3, suppress = True):
#     print(np.array(w1))
#     print(np.array(P1))

# feature_weights = []
# for i in range(len(preds)):
#     feature_weights.append((preds[i], w[i]))

# fw = sorted(feature_weights, key=lambda x:x[1], reverse=True)
# for f in fw:
#     print(f)

# for i in range(10):
#     bag_ = np.random.choice(range(len(fw)), size=4, p=softmax(w*10), replace = False)

#     print("--")
#     for x in bag_:
#         print(fw[x])

from abstraction.initialize import init_taxi_predicates

env, preds, env_cfg = generate_environment("Taxi")

print(len(preds))



class ExpertGenerator(Generator):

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