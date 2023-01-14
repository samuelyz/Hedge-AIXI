import json
import argparse
import logging
import os
import pandas as pd
import numpy as np
import itertools

from util import __DEBUG__
from datetime import datetime
from attrdict import AttrDict
from itertools import count



def train(agent, env, cfg, folder, display_ = False, log_ = True, track_weights = False):
    episode_durations = [500]
    episode_rewards   = []
    episode_probs     = []
    episode_actions   = []
    rewards_10k       = []
    avg_rewards       = []
    avg_prob          = []

    if track_weights:
        expert_ages    = []
        expert_weights = []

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
            rewards_10k.append(reward)
            avg_prob.append(percept_prob)
            avg_rewards.append([np.mean(rewards_10k[-2000:]),
                                np.mean(rewards_10k[-5000:]),
                                np.mean(rewards_10k),
                                agent.mean_reward()])
            
            if track_weights:
                expert_weights.append(agent.get_weights())
                expert_ages.append(agent.get_expert_ages())

            if len(avg_prob) > 500:
                avg_prob.pop(0)
            if len(rewards_10k) > 10000:
                rewards_10k.pop(0)

            msg = log_msg(avg_prob, rewards_10k, episode_t, episode_durations, t, (done or trunc), start_time, agent,
                        env, percept_prob, action, obs, reward)
            if display_:
                print(msg)

            if log_:
                logging.info(msg)

            if done or trunc or agent.age > cfg.steps:
                break

            state = next_state

            # if not agent.explored:
            #     input("here..")

            if __DEBUG__:
                if agent.age % 1000 == 0:
                    input("c..")

        episode_durations.append(t)
        episode_rewards.append(rewards)
        episode_probs.append(probs)
        episode_actions.append(actions)
        episode_t += 1

        save_data(episode_rewards, episode_durations, episode_probs, episode_actions, avg_rewards, expert_weights, folder)


def save_data(episode_rewards, episode_durations, episode_probs, episode_actions, avg_rewards, weights, ages, folder):
    df = pd.DataFrame(episode_rewards)
    df.to_csv(f"{folder}/rewards.csv")
    df = pd.DataFrame(episode_durations)
    df.to_csv(f"{folder}/episode_lengths.csv")
    df = pd.DataFrame(episode_probs)
    df.to_csv(f"{folder}/episode_probs.csv")
    df = pd.DataFrame(episode_actions)
    df.to_csv(f"{folder}/episode_actions.csv")
    df = pd.DataFrame(avg_rewards)
    df.to_csv(f"{folder}/avg_rewards.csv")
    df = pd.DataFrame(weights)
    df.to_csv(f"{folder}/expert_weights.csv")
    df = pd.DataFrame(ages)
    df.to_csv(f"{folder}/expert_ages.csv")



def log_msg(avg_prob,
            rewards,
            episode,
            episode_durations,
            t,
            done,
            start_time,
            agent,
            env,
            prob,
            action,
            obs,
            reward):

    message = f"Time            = {datetime.now() - start_time}\n" + \
              f"Total time      = {agent.age}\n" + \
              f"Episode         = {episode}\n" + \
              f"Step            = {t}\n" + \
              f"Finished        = {done}\n" + \
              f"Mean solve rate = {np.mean(episode_durations[-10:])}\n" + \
              f"Explored        = {agent.explored}\n" + \
              f"Explore rate    = {agent.explore_rate:.2f}\n" + \
              agent.info() + \
              f"Percept prob    = {prob:.3f}\n" + \
              f"Avg prob        = {np.mean(avg_prob):.3f}\n" + \
              f"a_t             = {action, env.action_text(action)}\n" + \
              f"o_t+1           = {env.obs_text(obs)}\n" + \
              f"r_t+1           = {reward:.2f}\n" + \
              f"mu 2k rewards   = {np.mean(rewards[-2000:]):.2f}\n" + \
              f"mu 5k rewards   = {np.mean(rewards[-5000:]):.2f}\n" + \
              f"mu 10k rewards  = {np.mean(rewards):.2f}\n" + \
              f"Mean avg reward = {agent.mean_reward():.2f}\n--\n" 

    return message
