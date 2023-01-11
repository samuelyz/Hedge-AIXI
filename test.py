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