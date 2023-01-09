import os
import sys
import pretty_errors
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from attrdict import AttrDict
from datetime import datetime

from environments.rps import RPS
from environments.stop_heist import StopHeist
from environments.custom_taxi import CustomTaxi
from environments.jackpot import MultiplesJackpot

from agents.random_agent import RandomAgent
from agents.phi_aixi_agent import PhiAIXI
from agents.expert_generator import ExpertGenerator

from abstraction.initialize import *
from abstraction.abstraction import Abstraction
import train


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

# abs_cfg = AttrDict(
#     {
#         "predicates"    : basic_rps(env_cfg)
#     }
# )

# agent_cfg = AttrDict(
#     {
#         "seed"          : 123,
#         "num_actions"   : env.num_actions,
#         "Abstraction"   : Abstraction(abs_cfg),
#         "reward_bits"   : 2,
#         "min_reward"    : min(env.reward_space),
#         "max_reward"    : max(env.reward_space),
#         "horizon"       : 10,
#         "discount"      : 0.99,
#         "use_discount"  : 0,
#         "explore_rate"  : 0.999,
#         "explore_decay" : 0.9999,
#         "base_rate"     : 0.01,
#         "explore_bias"  : 2,
#         "mc_sims"       : 100,
#         "n_threads"     : 1
#     }
# )

# agent = PhiAIXI(agent_cfg)


# ------------------------------------------------- #

# Stop Heist

# env_cfg = AttrDict(
#     {
#         "episode_length": 200,
#         "mu": 0.1,
#         "alpha": 1.8,
#         "beta": 0.1,
#         "decay": 0.9,
#         "threshold":0.5
#     }
# )

# env = StopHeist(env_cfg)

# abs_cfg = AttrDict(
#     {
#         "predicates"    : basic_heist(env_cfg)
#     }
# )

# agent_cfg = AttrDict(
#     {
#         "seed"          : 123,
#         "num_actions"   : env.num_actions,
#         "Abstraction"   : Abstraction(abs_cfg),
#         "reward_bits"   : 5,
#         "min_reward"    : min(env.reward_space),
#         "max_reward"    : max(env.reward_space),
#         "horizon"       : 10,
#         "discount"      : 0.99,
#         "use_discount"  : 0,
#         "explore_rate"  : 0.999,
#         "explore_decay" : 0.9999,
#         "base_rate"     : 0.01,
#         "explore_bias"  : 2,
#         "mc_sims"       : 100,
#         "n_threads"     : 5
#     }
# )

# agent = PhiAIXI(agent_cfg)

# ------------------------------------------------- #

# Taxi

env_cfg = AttrDict(
    {
        "episode_length": 8000,
        "reward_set"    : [-1, 0, 100],
        "nrows"         : 2,
        "ncols"         : 5,
        "nstates"       : 200,
        "locs"          : [(0,0), (0,4), (1,0), (1,3)],
        "map"           : ["+---------+",
                           "| : : : : |",
                           "| : : : : |",
                           "+---------+"
                          ],
    }
)

env = CustomTaxi(env_cfg)

# abs_cfg = AttrDict(
#     {
#         "predicates"    : basic_taxi(env_cfg)
#     }
# )

# agent_cfg = AttrDict(
#     {
#         "seed"          : 123,
#         "num_actions"   : env.num_actions,
#         "Abstraction"   : Abstraction(abs_cfg),
#         "reward_bits"   : 5,
#         "min_reward"    : min(env.reward_space),
#         "max_reward"    : max(env.reward_space),
#         "horizon"       : 10,
#         "discount"      : 0.99,
#         "use_discount"  : 0,
#         "explore_rate"  : 0.999,
#         "explore_decay" : 0.9999,
#         "base_rate"     : 0.01,
#         "explore_bias"  : 2,
#         "mc_sims"       : 100,
#         "n_threads"     : 10
#     }
# )

# agent = PhiAIXI(agent_cfg)


# ------------------------------------------------- #

# Jackpot

# env_cfg = AttrDict(
#     {
#         "episode_length": 5e4,
#         "multiples": [7, 11, 13, 19, 23, 29, 47],
#         "switch": False
#     }
# )

# env = MultiplesJackpot(env_cfg)

# abs_cfg = AttrDict(
#     {
#         "predicates"    : basic_jackpot(env_cfg)
#     }
# )

# agent_cfg = AttrDict(
#     {
#         "seed"          : 123,
#         "num_actions"   : env.num_actions,
#         "Abstraction"   : Abstraction(abs_cfg),
#         "reward_bits"   : 2,
#         "min_reward"    : min(env.reward_space),
#         "max_reward"    : max(env.reward_space),
#         "horizon"       : 10,
#         "discount"      : 0.99,
#         "use_discount"  : 0,
#         "explore_rate"  : 0.999,
#         "explore_decay" : 0.9999,
#         "base_rate"     : 0.01,
#         "explore_bias"  : 2,
#         "mc_sims"       : 100,
#         "n_threads"     : 10
#     }
# )

# agent = PhiAIXI(agent_cfg)

# ------------------------------------------------- #

# SEIR

# nodes_file = "environments/graphs/email-1k_bc_nodes.npy"
# g_file  = "environments/graphs/email-1k.npz"

# container   = np.load(g_file, allow_pickle = True)
# dat         = [container[x].item() for x in container.files]
# A           = dat[0]
# bc_nodes    = np.load(nodes_file)

# env_cfg = AttrDict(
#     {
#         "num_actions"           : 9,
#         "nodes"                 : bc_nodes,
#         "adj_matrix"            : A,
#         "N"                     : 1133,
#         "episode_length"        : 1000,
#         "transition_parameters" : [0.2, 0.3, 0.08, 0.01],
#         "observation_parameters": [0.1, 0.1, 0.8, 0.05, 0.1, 0.9, 0.9, 0.1],
#         "init_infectious"       : 3,
#         "weighting"             : 1,
#         "quarantine_cost"       : 1.0,
#         "vaccinate_cost"        : 0.5,
#         "resistance_levels"     : [1, 10, 20]
#     }
# )

# env = SEIR(env_cfg)

# Phi-AIXI

# abs_cfg = AttrDict(
#     {
#         "predicates"    : basic_seir(env_cfg)
#     }
# )
# 
# agent_cfg = AttrDict(
#     {
#         "seed"          : 123,
#         "num_actions"   : env.num_actions,
#         "Abstraction"   : Abstraction(abs_cfg),
#         "reward_bits"   : 2,
#         "min_reward"    : min(env.reward_space),
#         "max_reward"    : max(env.reward_space),
#         "horizon"       : 10,
#         "discount"      : 0.99,
#         "use_discount"  : 0,
#         "explore_rate"  : 0.999,
#         "explore_decay" : 0.9999,
#         "base_rate"     : 0.01,
#         "explore_bias"  : 2,
#         "mc_sims"       : 100,
#         "n_threads"     : 10
#     }
# )

# agent = PhiAIXI(agent_cfg)

# ------------------------------------------------- #

# HedgeAIXI

expert_cfg = AttrDict(
    {
        "seed"          : 123,
        "num_actions"   : env.num_actions,
        "Abstraction"   : None,
        "reward_bits"   : 2,
        "min_reward"    : min(env.reward_space),
        "max_reward"    : max(env.reward_space),
        "horizon"       : 10,
        "discount"      : 0.99,
        "use_discount"  : 0,
        "explore_rate"  : 0.999,
        "explore_decay" : 0.9999,
        "base_rate"     : 0.01,
        "explore_bias"  : 2,
        "mc_sims"       : 100,
        "n_threads"     : 10
    }
)

gen_cfg = AttrDict(
    {
        "seed"              : 123,
        "predicates"        : init_taxi_predicates(env_cfg),
        "n_samples"         : 25000,
        "model_size"        : 10,
        "n_trees"           : 250,
        "min_split"         : 0.1,
        "num_actions"       : env.num_actions,
        "expert_cfg"        : expert_cfg
    }
)

print(len(gen_cfg.predicates))

ExpGenerator = ExpertGenerator(gen_cfg)
p_obs = None
obs, info_ = env.reset()
ExpGenerator.get_state(None, obs, 0, info_)
for t in range(1, int(1e5)):
    start_time = datetime.now()
    action = np.random.choice(range(6))
    obs, reward, done, trunc, _ = env.step(action)
    ExpGenerator.get_state(action, obs, reward, info_)
    ExpGenerator.update(action, reward)

    # print(f"{p_obs}, {action} -> {reward}")
    # input("c..")

    delta = datetime.now() - start_time
    # print(f"time: {delta}")

    if (t % 5000) == 0:
        print(t)
        start_t = datetime.now()
        ExpGenerator.generate_models(1)
        delta_t = datetime.now() - start_t
        print(f"model generation time: {delta_t}")

    p_obs = obs

# run_cfg = AttrDict(
#     {
#         "steps": 1000
#     }
# )


# train.train(agent, env, run_cfg, display_= True, log_ = False)