import sys
import numpy as np
from attrdict import AttrDict

from agents.expert_aixi_agent import HedgeAIXI, MarkovHedgeAIXI
from agents.phi_aixi_agent import PhiAIXI
from agents.phi_utree_agent import Phi_UTree
from agents.random_agent import RandomAgent
from agents.expert_generator import *

def generate_agent(agent_name, env, predicates, run_cfg):
    if agent_name == "HedgeAIXI":
        expert_cfg = AttrDict(
            {
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : None,
                "reward_bits"   : 6,
                "min_reward"    : min(env.reward_space),
                "max_reward"    : max(env.reward_space),
                "horizon"       : 14,
                "discount"      : 0.99,
                "use_discount"  : 0,
                "explore_rate"  : 0.999,
                "explore_decay" : 0.9999,
                "base_rate"     : 0.03,
                "explore_bias"  : 2,
                "mc_sims"       : 10,
                "n_threads"     : 10
            }
        )

        gen_cfg = AttrDict(
            {
                "seed"              : 123,
                "predicates"        : predicates,
                "n_samples"         : 2000,
                "model_size"        : 16,
                "n_trees"           : 250,
                "min_split"         : 0.01,
                "num_actions"       : env.num_actions,
                "expert_cfg"        : expert_cfg,
                "p"                 : 0.4,
                "pretrain"          : True,
                "num_useful"        : 16
            }
        )

        ExpGenerator = TestGenerator(gen_cfg) # initialize_expert_generator(ExpertGenerator(gen_cfg), env, gen_cfg, False)

        M = 10

        agent_cfg = AttrDict(
            {
                "model_generator"   : ExpGenerator,
                "n_models"          : M,
                "eta"               : 5e-4, # np.sqrt(8 * np.log(M) / run_cfg.steps),
                "update_t"          : 10000,
                "num_actions"       : env.num_actions,
                "explore_rate"      : 0.9995,
                "explore_decay"     : 0.99997,
                "base_rate"         : 0.01
            }
        )

        agent = HedgeAIXI(agent_cfg)

    elif agent_name == "MarkovHedgeAIXI":
        print("TODO.")
        sys.exit(1)

    elif agent_name == "PhiAIXI":
        abs_cfg = AttrDict(
            {
                "predicates"    : predicates[:18]
            }
        )

        agent_cfg = AttrDict(
            {
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : Abstraction(abs_cfg),
                "reward_bits"   : 6,
                "min_reward"    : min(env.reward_space),
                "max_reward"    : max(env.reward_space),
                "horizon"       : 14,
                "discount"      : 0.99,
                "use_discount"  : 0,
                "explore_rate"  : 0.999,
                "explore_decay" : 0.9999,
                "base_rate"     : 0.03,
                "explore_bias"  : 2,
                "mc_sims"       : 10,
                "n_threads"     : 10
            }
        )

        agent = PhiAIXI(agent_cfg)

    elif agent_name == "Phi_UTree":
        print("TODO.")

    elif agent_name == "RandomAgent":
        agent_cfg = AttrDict(
            {
                "seed"          : 123,
                "num_actions"   : env.num_actions
            }
        )

        agent = RandomAgent(agent_cfg)

    return agent, agent_cfg
