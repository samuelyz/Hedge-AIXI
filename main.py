import pretty_errors
import os
import sys
import json
import argparse
import logging
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from attrdict import AttrDict

from train import train
from agents.generate_agent import *
from environments.generate_env import generate_environment



def logging_config(path):
    logging.basicConfig(filename=f"{path}/info.log",
                    filemode='w',
                    format='%(asctime)s: %(message)s',
                    level=logging.INFO)


def make_directory(path):
    if not os.path.exists(path):
        os.mkdir(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--environment", help="environment name")
    parser.add_argument("-a", "--agent", help="agent name")
    parser.add_argument("-f", "--folder", help="experiment name")
    parser.add_argument("-t", "--timesteps", help="timesteps")

    args = parser.parse_args()
    folder = f"results/{args.folder}"
    make_directory(folder)
    logging_config(folder)

    run_cfg = AttrDict(
        {
            "steps": int(float(args.timesteps))
        }
    )

    # Setup env
    env, preds, env_cfg = generate_environment(args.environment)

    # Setup agent
    if (args.agent).lower() == "hedgeaixi":
        agent, agent_cfg = setup_hedge_agent(args.environment, env, preds, env_cfg, run_cfg)
    elif (args.agent).lower() == "phiaixi":
        agent, agent_cfg = setup_phi_agent(args.environment, env, preds, env_cfg, run_cfg)
    elif (args.agent).lower() == "utree":
        agent, agent_cfg = setup_utree_agent("utree", args.environment, env, preds, env_cfg, run_cfg)
    elif (args.agent).lower() == "parss":
        agent, agent_cfg = setup_utree_agent("parss", args.environment, env, preds, env_cfg, run_cfg)

    # Run
    train(agent, env, run_cfg, folder, display_= True, log_ = True)