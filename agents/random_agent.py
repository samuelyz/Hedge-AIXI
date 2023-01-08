import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from agents.agent import Agent

class RandomAgent(Agent):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)

    def encode_reward(self, reward):
        return super().encode_reward(reward)

    def model_update(self, action, state, reward):
        self.total_reward += reward
        self.age += 1

    def policy(self):
        return self.random_action()

    def percept_probability(self):
        return 0.0

    def info(self):
        return ""