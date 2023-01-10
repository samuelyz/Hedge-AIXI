import json
import argparse
import logging
import os
import pandas as pd
import numpy as np
import itertools

from datetime import datetime
from attrdict import AttrDict
from itertools import count



def train(agent, env, cfg, display_ = False, log_ = True):
    episode_durations = []
    episode_rewards   = []
    episode_probs     = []
    episode_actions   = []

    episode_t         = 0
    while agent.age < cfg.steps:
        agent.reset()
        obs, info_ = env.reset()
        action = None
        reward = 0
        state = agent.get_state(action, obs, reward, info_)

        probs    = []
        rewards  = []
        actions  = []
        for t in count():
            start_time = datetime.now()
            action = agent.policy(state)
            obs, reward, done, trunc, _ = env.step(action)
            next_state = agent.get_state(action, obs, reward, info_)
            
            percept_prob = agent.predict(state, action, next_state, reward)
            agent.model_update(state, action, next_state, reward)

            rewards.append(reward)
            actions.append(action)
            probs.append(percept_prob)

            msg = log_msg(episode_t, t, (done or trunc), start_time, agent,
                        env, percept_prob, action, obs, reward)
            if display_:
                print(msg)

            if log_:
                logging.info(msg)

            if done or trunc or agent.age > cfg.steps:
                break

            state = next_state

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
              f"Percept prob    = {prob:.3f}\n" + \
              f"a_t             = {action, env.action_text(action)}\n" + \
              f"o_t+1           = {env.obs_text(obs)}\n" + \
              f"r_t+1           = {reward:.2f}\n" + \
              f"Mean avg reward = {agent.mean_reward():.2f}\n--\n" 
    return message
