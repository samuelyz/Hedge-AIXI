import json
import argparse
import logging
import os
import pandas as pd
import numpy as np
from datetime import datetime

from attrdict import AttrDict
from itertools import count


def train(agent, env, cfg):
    while agent.age < cfg.steps:
        agent.reset()
        obs, info_ = env.reset()
        action = None
        reward = 0
        state = agent.get_state(action, obs, reward, info_)

        for t in count():
            action = agent.policy(state)
            obs, reward, done, trunc, _ = env.step(action)
            next_state = agent.get_state(action, obs, reward, info_)
            agent.model_update(action, next_state, reward)

            if done or trunc:
                break

            state = next_state


def train_loop(agent, env, cfg, display_ = False, log_ = True):
    episode_durations = []
    episode_rewards   = []
    episode_probs     = []
    episode_actions   = []

    episode_t         = 0
    while agent.age < cfg.steps:
        agent.reset()
        obs, info_   = env.reset()
        done, trunc = False, False
        reward   = 0 # ! CHECK
        probs    = []
        rewards  = []
        actions  = []
        for t in count():
            start_time = datetime.now()
            # Update internal representation with percept.
            agent.update_percept(obs, reward, info_)
            percept_prob = agent.percept_probability()
            action = agent.policy()
            obs, reward, done, trunc, info_ = env.step(action)

            # Update agent.
            agent.update_action(action)
            agent.model_update()

            rewards.append(reward)
            actions.append(action)
            probs.append(percept_prob)

            msg = log_msg(episode_t, t, (done or trunc), start_time, agent,
                        env, percept_prob, action, obs, reward)
            if display_:
                print(msg)
            if log_:
                logging.info(msg)

            if done or trunc:
                break

        print(agent.total_reward, agent.reward, agent.age)

        episode_durations.append(t)
        episode_rewards.append(rewards)
        episode_probs.append(probs)
        episode_actions.append(actions)
        episode_t += 1


def log_msg(episode, t, done, start_time, agent, env, prob, action, obs, reward):
    message = f"Episode         = {episode}\n" + \
              f"Step            = {t}\n" + \
              f"Finished        = {done}\n" + \
              f"Explored        = {agent.explored}\n" + \
              agent.info() + \
              f"Time            = {datetime.now() - start_time}\n" + \
              f"Percept prob    = {prob}\n" + \
              f"a_t             = {action, env.action_text(action)}\n" + \
              f"o_t+1           = {obs, env.obs_text(obs)}\n" + \
              f"r_t+1           = {reward}\n" + \
              f"Mean avg reward = {agent.mean_reward()}\n--\n" 
    return message
