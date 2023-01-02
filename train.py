import json
import argparse
import logging
import os
import pandas as pd
import numpy as np
import datetime

from attrdict import AttrDict
from itertools import count


def train_loop(agent, env, cfg):
    episode_durations = []
    episode_rewards   = []
    episode_probs     = []
    episode_actions   = []

    episode_t         = 0
    while agent.age < cfg.steps:
        agent.episode_reset()
        obs, info_   = env.reset()
        reward   = 0 # ! CHECK
        probs    = []
        rewards  = []
        actions  = []
        for t in count():
            start_time = datetime.now()
            # Update internal representation with percept.
            agent.update_percept(obs, reward)
            percept_prob = agent.percept_probability()
            action = agent.policy()
            obs, reward, done, trunc, info_ = env.step(action)

            # Update agent.
            agent.update_action(action)
            agent.model_update()

            rewards.append(reward)
            actions.append(action)
            probs.append(percept_prob)

            print_message(episode_t, t, (done or trunc), start_time, agent,
                         percept_prob, action, obs, reward)

            if done or trunc:
                break

        episode_durations.append(t)
        episode_rewards.append(rewards)
        episode_probs.append(probs)
        episode_actions.append(actions)
        episode_t += 1



def print_message(episode, t, done, start_time, agent, prob, action, obs, reward, log_ = True):
    
    message = f"Episode         = {episode}\n" + \
              f"Step            = {t}\n" + \
              f"Finished        = {done}\n" + \
              f"Explore rate    = {agent.explore_rate}\n" + \
              f"Explored        = {agent.explored}\n" + \
              f"Time            = {datetime.now() - start_time}\n" + \
              f"Percept prob    = {prob}\n" + \
              f"a_t             = {action}\n" + \
              f"o_t+1           = {obs}\n" + \
              f"r_{t+1}         = {reward}\n" + \
              f"Mean avg reward = {agent.mean_avg_reward()}"

    print(message)
    if log_:
        logging.info(message)
