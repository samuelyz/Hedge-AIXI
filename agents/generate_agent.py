import sys
import numpy as np
from attrdict import AttrDict

from agents.expert_aixi_agent import HedgeAIXI, MarkovHedgeAIXI
from agents.phi_aixi_agent import PhiAIXI
from agents.phi_utree_agent import Phi_UTree
from agents.random_agent import RandomAgent
from agents.expert_generator import *


def setup_hedge_agent(env_name, env, predicates, env_cfg,  run_cfg):
    if env_name == "RPS":
        expert_cfg = AttrDict(
            {
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : None,
                "reward_bits"   : 2,
                "min_reward"    : min(env.reward_space),
                "max_reward"    : max(env.reward_space),
                "horizon"       : 4,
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
                "model_size"        : 4,
                "n_trees"           : 250,
                "min_split"         : 0.01,
                "num_actions"       : env.num_actions,
                "expert_cfg"        : expert_cfg,
                "p"                 : 0.4,
                "pretrain"          : True,
                "num_useful"        : 4
            }
        )

        ExpGenerator = ScheduledGenerator(gen_cfg) # initialize_expert_generator(ExpertGenerator(gen_cfg), env, gen_cfg, False)

        M = 8

        agent_cfg = AttrDict(
            {
                "model_generator"   : ExpGenerator,
                "n_models"          : M,
                "eta"               : 10*np.sqrt(8 * np.log(M) / run_cfg.steps),
                "update_t"          : 2500,
                "num_actions"       : env.num_actions,
                "explore_rate"      : 0.999,
                "explore_decay"     : 0.9999,
                "base_rate"         : 0.01
            }
        )

        agent = HedgeAIXI(agent_cfg)

    elif env_name == "Taxi":
        expert_cfg = AttrDict(
            {
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : None,
                "min_reward"    : min(env.reward_space),
                "max_reward"    : max(env.reward_space),
                "reward_set"    : env_cfg.reward_set,
                "aggregate"     : False,
                "horizon"       : 14,
                "discount"      : 0.99,
                "use_discount"  : 1,
                "explore_rate"  : 0.999,
                "explore_decay" : 0.9999,
                "base_rate"     : 0.03,
                "explore_bias"  : 2,
                "mc_sims"       : 50,
                "n_threads"     : 10
            }
        )

        gen_cfg = AttrDict(
            {
                "seed"              : 123,
                "predicates"        : predicates,
                "model_size"        : 17,
                "num_useful"        : 17,
                "num_actions"       : env.num_actions,
                "expert_cfg"        : expert_cfg,
                "p"                 : 0.1,
                "increment"         : 0.05,
                "ordered"           : True,
                "pretrain"          : True
            }
        )

        ExpGenerator = ScheduledGenerator(gen_cfg) # initialize_expert_generator(ExpertGenerator(gen_cfg), env, gen_cfg, False)
        M = 6

        agent_cfg = AttrDict(
            {
                "model_generator"   : ExpGenerator,
                "n_models"          : M,
                "eta"               : np.sqrt(8 * np.log(M) / run_cfg.steps),
                "update_t"          : 4000,
                "num_actions"       : env.num_actions,
                "explore_rate"      : 0.9995,
                "explore_decay"     : 0.99999,
                "base_rate"         : 0.1
            }
        )

        agent = HedgeAIXI(agent_cfg)

    elif env_name == "StopHeist":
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

        ExpGenerator = ScheduledGenerator(gen_cfg) # initialize_expert_generator(ExpertGenerator(gen_cfg), env, gen_cfg, False)

        M = 6

        agent_cfg = AttrDict(
            {
                "model_generator"   : ExpGenerator,
                "n_models"          : M,
                "eta"               : np.sqrt(8 * np.log(M) / run_cfg.steps),
                "update_t"          : 2500,
                "num_actions"       : env.num_actions,
                "explore_rate"      : 0.9995,
                "explore_decay"     : 0.99997,
                "base_rate"         : 0.01
            }
        )

        agent = HedgeAIXI(agent_cfg)

    elif env_name == "Jackpot":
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

        ExpGenerator = ScheduledGenerator(gen_cfg) # initialize_expert_generator(ExpertGenerator(gen_cfg), env, gen_cfg, False)

        M = 6

        agent_cfg = AttrDict(
            {
                "model_generator"   : ExpGenerator,
                "n_models"          : M,
                "eta"               : np.sqrt(8 * np.log(M) / run_cfg.steps),
                "update_t"          : 2500,
                "num_actions"       : env.num_actions,
                "explore_rate"      : 0.9995,
                "explore_decay"     : 0.99997,
                "base_rate"         : 0.01
            }
        )

        agent = HedgeAIXI(agent_cfg)

    elif env_name == "SEIR":
        expert_cfg = AttrDict(
            {
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : None,
                "min_reward"    : min(env.reward_space),
                "max_reward"    : max(env.reward_space),
                "reward_set"    : env_cfg.reward_set,
                "aggregate"     : True,
                "horizon"       : 10,
                "discount"      : 0.99,
                "use_discount"  : 1,
                "explore_rate"  : 0.99999,
                "explore_decay" : 0.9999993,
                "base_rate"     : 0.01,
                "explore_bias"  : 2,
                "mc_sims"       : 20,
                "n_threads"     : 10
            }
        )

        gen_cfg = AttrDict(
            {
                "seed"              : 123,
                "predicates"        : predicates,
                "model_size"        : 20,
                "num_useful"        : 60,
                "num_actions"       : env.num_actions,
                "expert_cfg"        : expert_cfg,
                "p"                 : 0.1,
                "increment"         : 0.05,
                "ordered"           : False,
                "pretrain"          : True,
                "p1"                : 10,
                "p2"                : 8
            }
        )


        ExpGenerator = DelayedGenerator(gen_cfg)
        M = 6

        agent_cfg = AttrDict(
            {
                "model_generator"   : ExpGenerator,
                "n_models"          : M,
                "eta"               : np.sqrt(8 * np.log(M) / run_cfg.steps),
                "update_t"          : 4000,
                "num_actions"       : env.num_actions,
                "explore_rate"      : 0.99999,
                "explore_decay"     : 0.99999,
                "base_rate"         : 0.04
            }
        )

        agent = HedgeAIXI(agent_cfg)

    return agent, agent_cfg



def setup_phi_agent(env_name, env, predicates, run_cfg):
    abs_cfg = AttrDict(
        {
            "predicates"    : predicates[:20]
        }
    )

    agent_cfg = AttrDict(
        {
            "id"            : 0,
            "seed"          : 5701659,
            "num_actions"   : env.num_actions,
            "Abstraction"   : Abstraction(abs_cfg),
            "reward_bits"   : 6,
            "min_reward"    : min(env.reward_space),
            "max_reward"    : max(env.reward_space),
            "horizon"       : 10,
            "discount"      : 0.99,
            "use_discount"  : 0,
            "explore_rate"  : 0.9995,
            "explore_decay" : 0.99997,
            "base_rate"     : 0.01,
            "explore_bias"  : 2,
            "mc_sims"       : 50,
            "n_threads"     : 10
        }
    )

    agent = PhiAIXI(agent_cfg)

    return agent, agent_cfg


"""
- how often to add splits: try 1000, 4000?
- how many splits to add each time?
- 

"""

def setup_utree_agent(eval_method, env_name, env, predicates, env_cfg, run_cfg):
    abs_cfg     = AttrDict({"predicates"    : predicates})

    if env_name == "Taxi":
        agent_cfg   = AttrDict(
            {
                "id"            : 0,
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : Abstraction(abs_cfg),
                "nsplits"       : len(abs_cfg.predicates),
                "eval_method"   : eval_method,
                "discount"      : 0.99,
                "explore_rate"  : 0.9995,
                "explore_decay" : 0.99997,
                "base_rate"     : 0.03,
                "update_t"      : 1000,
                "num_useful"    : 17,
                "max_splits"    : 10,
                "p"             : 0.1,
                "increment"     : 0.05
            }
        )

    elif env_name == "RPS":

        agent_cfg = AttrDict(
            {
                "id"            : 0,
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : Abstraction(abs_cfg),
                "nsplits"       : len(abs_cfg.predicates),
                "eval_method"   : eval_method,
                "discount"      : 0.99,
                "explore_rate"  : 0.999,
                "explore_decay" : 0.9999,
                "base_rate"     : 0.03,
                "update_t"      : 1000,
                "num_useful"    : 4,
                "max_splits"    : 4,
                "p"             : 0.1,
                "increment"     : 0.05
            }
        )

    elif env_name == "SEIR":
        agent_cfg   = AttrDict(
            {
                "id"            : 0,
                "seed"          : 5701659,
                "num_actions"   : env.num_actions,
                "Abstraction"   : Abstraction(abs_cfg),
                "nsplits"       : len(abs_cfg.predicates),
                "eval_method"   : eval_method,
                "discount"      : 0.99,
                "explore_rate"  : 0.9995,
                "explore_decay" : 0.99997,
                "base_rate"     : 0.03,
                "update_t"      : 1000,
                "num_useful"    : 20,
                "max_splits"    : 20,
                "p"             : 0.1,
                "increment"     : 0.05
            }
        )

    else:
        print("Other envs not implemented for utree.")
        sys.exit(1)

    agent = Phi_UTree(agent_cfg)

    return agent, agent_cfg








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

        ExpGenerator = ScheduledGenerator(gen_cfg) # initialize_expert_generator(ExpertGenerator(gen_cfg), env, gen_cfg, False)

        M = 6

        agent_cfg = AttrDict(
            {
                "model_generator"   : ExpGenerator,
                "n_models"          : M,
                "eta"               : 5e-4, # np.sqrt(8 * np.log(M) / run_cfg.steps),
                "update_t"          : 2500,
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
                "predicates"    : predicates[:17]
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
                "n_threads"     : 1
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
