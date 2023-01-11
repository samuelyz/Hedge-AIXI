import pretty_errors
import os
import sys
import argparse
import logging
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from attrdict import AttrDict

from train import train
from agents.generate_agent import generate_agent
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

    env, preds, env_cfg = generate_environment(args.environment)
    agent, agent_cfg = generate_agent(args.agent, env, preds, run_cfg)

    train(agent, env, run_cfg, folder, display_= True, log_ = True)