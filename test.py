from environments.generate_env import generate_environment
from sklearn.ensemble import RandomForestClassifier
import numpy as np


def get_state(preds, action, obs, reward):
    if action != None:
        for feature in preds:
            feature.update_action(action)
    for feature in preds:
        feature.update_percept(obs, reward)

    return [x.evaluate() for x in preds]

env, preds, env_cfg = generate_environment("RPS")

X = []
Y = []

p_obs = None
p_reward = None
obs, _ = env.reset()
state = get_state(preds, None, obs, 0)
for t in range(2000):
    action = np.random.choice([0,1,2])
    obs, reward, done, trunc, _ = env.step(action)
    next_state = get_state(preds, action, obs, reward)

    print(f"{state} {p_obs} {p_reward} {action} -> {obs} {reward}")
    X.append(state)
    Y.append(reward)

    p_obs = obs
    p_reward = reward
    state = next_state

clf_ = RandomForestClassifier(random_state = 123, criterion = "entropy")

clf_.fit(X, Y)

print(clf_.feature_importances_)

w = clf_.feature_importances_ / np.sum(clf_.feature_importances_)
print(w)

feature_weights = []
for i in range(len(preds)):
    feature_weights.append((preds[i], w[i]))

fw = sorted(feature_weights, key=lambda x:x[1], reverse=True)
for f in fw:
    print(f)