import numpy as np

from attrdict import AttrDict

from environments.custom_taxi import CustomTaxi
from environments.rps import RPS
from environments.jackpot import MultiplesJackpot
from environments.stop_heist import StopHeist
from environments.seir import SEIR
from abstraction.initialize import *

def generate_environment(env_name):
    if env_name == "RPS":
        env_cfg = AttrDict(
            {
                "environment"   : "RPS",
                "episode_length": 1e6,
                "switch"        : False,
                "reward_set"    : [0,1,2]
            }
        )
        predicates = init_rps_predicates(env_cfg)
        env = RPS(env_cfg)


    elif env_name == "Taxi":
        env_cfg = AttrDict(
            {
                "episode_length": 1000,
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
                "switch"        : False
            }
        )
        predicates = init_taxi_predicates(env_cfg)
        env = CustomTaxi(env_cfg)

    
    elif env_name == "StopHeist":
        env_cfg = AttrDict(
            {
                "episode_length": 200,
                "mu"            : 0.1,
                "alpha"         : 1.8,
                "beta"          : 0.1,
                "decay"         : 0.9,
                "threshold"     : 0.5,
                "switch"        : False,
                "reward_set"    : [-10, -1, 0, 10]
            }
        )
        predicates = init_heist_predicates(env_cfg)
        env = StopHeist(env_cfg)


    elif env_name == "Jackpot":
        env_cfg = AttrDict(
            {
                "episode_length": 5e4,
                "multiples"     : [7, 11, 13], # , 19, 23, 29, 47],
                "switch"        : False,
                "reward_set"    : [-1, 0, 10]
            }
        )
        predicates = predicates = init_jackpot_predicates(env_cfg)
        env = MultiplesJackpot(env_cfg)


    elif env_name == "SEIR":
        nodes_file = "environments/graphs/email-1k_bc_nodes.npy"
        g_file  = "environments/graphs/email-1k.npz"

        container   = np.load(g_file, allow_pickle = True)
        dat         = [container[x].item() for x in container.files]
        A           = dat[0]
        bc_nodes    = np.load(nodes_file)

        env_cfg = AttrDict(
            {
                "num_actions"           : 9,
                "nodes"                 : bc_nodes,
                "adj_matrix"            : A,
                "N"                     : 1133,
                "episode_length"        : 1000,
                "transition_parameters" : [0.2, 0.3, 0.08, 0.01],
                "observation_parameters": [0.1, 0.1, 0.9, 0.01, 0.05, 0.9, 0.9, 0.05],
                "init_infectious"       : 3,
                "weighting"             : 1,
                "quarantine_cost"       : 1,
                "vaccinate_cost"        : 0.5,
                "resistance_levels"     : [1, 2, 4],
                "reward_set"            : list(range(-15, 16)),
                "switch"                : False
            }
        )
        predicates = init_epidemic_preds(env_cfg) # init_epidemic_predicates(env_cfg)
        env = SEIR(env_cfg)

    return env, predicates, env_cfg


