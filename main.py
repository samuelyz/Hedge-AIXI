import os
import sys
import pretty_errors
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from attrdict import AttrDict

from environments.stop_heist import StopHeist
from agents.random_agent import RandomAgent
from train import train_loop

reward_len = 2
n_threads = 1
horizon = 10
discount = 0.99
use_discount = 0
explore_bias = 2
state_len = 4
action_len = 2
max_reward = 4
num_actions = 4
mc_sims = 10

# ------------------------------------------------- #

# RPS

# env_cfg = AttrDict({
#     "environment": "RPS",
#     "episode_length":100,
#     "switch": False
# })

# env = RPS(env_cfg)

# ------------------------------------------------- #

# Stop Heist

env_cfg = AttrDict(
    {
        "episode_length": 200,
        "mu": 0.1,
        "alpha": 1.8,
        "beta": 0.1,
        "decay": 0.9,
        "threshold":0.5
    }
)

env = StopHeist(env_cfg)

# ------------------------------------------------- #



agent_cfg = AttrDict(
    {
        "seed": 123,
        "num_actions": env.num_actions
    }
)

agent = RandomAgent(agent_cfg)


run_cfg = AttrDict(
    {
        "steps": 1000
    }
)






train_loop(agent, env, run_cfg, display_= True, log_ = False)