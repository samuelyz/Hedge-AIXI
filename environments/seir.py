import sys
import math
import random
import numpy as np
import gymnasium as gym
import torch
import networkx as nx
import copy

import util

from gymnasium import spaces
from typing import Tuple, NewType

status_enum = util.enum('Susceptible', 'Exposed', 'Infectious', 'Recovered')
action_enum = util.enum('DoNothing', 'Vaccinate', 'Quarantine')
obs_enum = util.enum('Negative', 'Positive', 'Unknown')


sSusceptible        = status_enum.Susceptible
sExposed            = status_enum.Exposed
sInfectious         = status_enum.Infectious
sRecovered          = status_enum.Recovered

oPositive           = obs_enum.Positive
oNegative           = obs_enum.Negative
oUnknown            = obs_enum.Unknown

aQuarantine         = action_enum.Quarantine
aVaccinate          = action_enum.Vaccinate
aDoNothing          = action_enum.DoNothing


class SEIR(gym.Env):

    def __init__(self, cfg = None) -> None:
        super().__init__()

        assert(cfg.num_actions % 2 == 1)

        # Config settings
        assert(cfg)
        self.num_actions        = cfg.num_actions
        self.num_Q              = int((self.num_actions - 1) / 2)

        self.A                  = cfg.adj_matrix
        self.nodes              = cfg.nodes # bc nodes.

        self.episode_length     = cfg.episode_length
        self.t_params           = cfg.transition_parameters
        self.o_params           = cfg.observation_parameters
        self.init_infectious    = cfg.init_infectious
        self.w                  = cfg.weighting
        self.N                  = self.A.shape[0]
        self.Q_cost             = cfg.quarantine_cost
        self.V_cost             = cfg.vaccinate_cost
        self.resistance_levels  = cfg.resistance_levels
        self.action_space       = spaces.Discrete(self.num_actions)
        self.observation_space  = spaces.MultiDiscrete(np.ones(self.N)* 4) # 4 valid states per node.
        self.reward_space       = [-(self.w * self.N + self.N), 2.0 * self.N]

        # Initialize
        self.state              = None
        self.resistance         = None
        self.base_action_map    = self.init_actions()
        self.action_map         = copy.deepcopy(self.base_action_map)
        self.t                  = None


    def reset(self):
        self.state = self.init_state()
        self.resistance = self.init_resistance()
        self.action_map = self.init_actions()
        self.t = 0
        obs = self.generate_observation(self.state)

        print(self.resistance)
        return obs, None


    def step(self, action):
        # Step environment
        a = self.decode_action(action)
        s = self.transition_state(a)

        # Check for termination
        done = self.is_terminal(s)
        trunc = self.t >= self.episode_length

        # Generate percept
        obs, reward = self.generate_percept(s, a)

        # Update
        self.t += 1
        self.generate_actions(s)

        return obs, reward, done, trunc, None


    def decode_action(self, a):
        return self.action_map[a]


    def display_action(self, a):
        action = self.decode_action(a)
        A = np.array([np.sum(action == aDoNothing), np.sum(action == aQuarantine)])
        return A / self.N


    def is_terminal(self, state):
        return (np.sum(state == sInfectious) + np.sum(state == sExposed)) == 0


    def generate_percept(self, state, action):
        obs = self.generate_observation(state)
        reward = self.generate_reward(state, action)
        return obs, reward


    def generate_reward(self, state, action):
        obs = self.generate_observation(state)

        if self.is_terminal(state):
            return 2.0 * self.N

        a_cost = (np.sum(action == aQuarantine) * self.Q_cost + np.sum(action == aVaccinate) * self.V_cost)
        e_cost = np.sum(state == sExposed) + np.sum(state == sInfectious)
        return -(self.w * e_cost + a_cost)


    def generate_observation(self, state):
        alpha, mu = self.o_params[:4], self.o_params[4:]

        obs = np.full(self.N, oUnknown, dtype=np.int8)
        a_rands = self.np_random.random(self.N, dtype=np.float32)
        p_rands = self.np_random.random(self.N, dtype=np.float32)

        for s, a, p in zip([sSusceptible, sExposed, sInfectious, sRecovered], alpha, mu):
            o_ind = a_rands < a
            s_ind = np.logical_and(state == s, o_ind)
            p_ind = p_rands < p
            pos_ind = np.logical_and(s_ind, p_ind)
            neg_ind = np.logical_and(s_ind, np.logical_not(p_ind))
            obs[pos_ind] = oPositive
            obs[neg_ind] = oNegative

        return obs


    def generate_actions(self, state):
        """
        Add quarantine of tested positive nodes to quarantine actions.
        """
        obs = self.generate_observation(state)
        p_ind = (obs == oPositive)
        for i in range(self.num_actions - self.num_Q, self.num_actions):
            action = np.copy(self.base_action_map[i])
            action[p_ind] = aQuarantine
            self.action_map[i] = action
            

    def transition_state(self, action):
        beta, sigma, gamma, xi = self.t_params

        rng = self.np_random
        resistance = self.resistance
        states = self.state
        states = states.reshape(1, -1)
        state_new = np.copy(states)

        # Perform vaccinate actions
        vacc_ind = (action == aVaccinate)
        B1 = np.logical_and(resistance == [0], vacc_ind)
        B2 = np.logical_and(resistance == self.resistance_levels[1], vacc_ind)
        resistance[B1] = self.resistance_levels[1]
        resistance[B2] = self.resistance_levels[2]

        rands = rng.random(size = states.shape[1], dtype=np.float32)
        i_ind = (states == sInfectious)
        nq_ind = (action != aQuarantine)  # non-quarantined nodes

        # S -- (\beta) --> E
        # excluding quarantined infectious neighbours
        K = self.A.dot(np.logical_and(i_ind, nq_ind).T.astype(np.uint32)).T 
        q = 1. - beta
        pr = (1. - np.power(q, K, dtype=np.float32)) * 1/resistance; del q, K
        s2e_ind = np.logical_and.reduce([rands < pr, states == sSusceptible, nq_ind.reshape(1, -1)]); del pr
        state_new[s2e_ind] = sExposed; del s2e_ind

        # E -- (\sigma) --> I
        e2i_ind = np.logical_and(rands < sigma, states == sExposed)
        state_new[e2i_ind] = sInfectious; del e2i_ind
        
        # I -- (\gamma) --> R
        i2r_ind = np.logical_and(rands < gamma, i_ind); del i_ind
        state_new[i2r_ind] = sRecovered; del i2r_ind

        # R -- (\xi) --> S
        r2s_ind = np.logical_and(rands < xi, states == sRecovered)
        state_new[r2s_ind] = sSusceptible

        # Store new state
        state_new = np.squeeze(state_new)
        self.state = state_new

        return self.state


    def init_actions(self):
        """
        Actions as subsets of best degree centrality nodes. 
        1 action reserved for doing nothing, the rest split evenly between 
        quarantine and vaccination.
        """

        # NOTE: These are the DC nodes. This is different from previous implementation
        action_map = {0: np.full(self.N, aDoNothing)}
        base_action = np.full(self.N, aDoNothing)
        nodes = self.nodes

        count = 1
        nA = self.num_Q
        for p in np.linspace(0.25, 1.0, nA):
            a = np.copy(base_action)
            a[nodes[:math.floor(p*self.N)]] = aVaccinate
            action_map[count] = a
            count += 1

        for p in np.linspace(0.25, 1.0, nA):
            a = np.copy(base_action)
            a[nodes[:math.floor(p*self.N)]] = aQuarantine
            action_map[count] = a
            count += 1

        assert(len(action_map) == self.num_actions)

        return action_map


    def init_state(self):
        return self.normal_state_init(self.init_infectious)


    def init_resistance(self):
        return np.ones(self.N).astype(np.float32)


    def normal_state_init(self, n):
        state = np.zeros(self.N).astype(np.float32)
        state[:] = sSusceptible
        for i in range(n):
            state[self.np_random.integers(0, high=self.N)] = sInfectious
        return state

    def action_text(self, action):
        action = self.decode_action(action)
        return f"({np.sum(action == aDoNothing)/self.N:.2f}, {np.sum(action == aVaccinate)/self.N:.2f}, {np.sum(action == aQuarantine)/self.N:.2f})"

    def obs_text(self, obs):
        #      f"o_t+1           = {env.obs_text(obs)}\n"
        return f"{np.sum(obs == oNegative)}, {np.sum(obs == oPositive)}, {np.sum(obs == oUnknown)}\n" + \
               f"s_t+1           = {np.sum(self.state == sSusceptible)}, {np.sum(self.state == sExposed)}, {np.sum(self.state == sInfectious)}, {np.sum(self.state == sRecovered)}"


def generate_SEIR_parameters(base_params, K):
    params = []
    mu = np.array(base_params)

    params = np.random.normal(mu, mu/3, size=(K-1,4))

    # Loop to ensure SEIR parameters make sense
    while True:
        if np.all(params > 0) and np.all(params < 1.0):
            break
        params = np.random.normal(mu, mu/3, size=(K-1,4))

    params = np.vstack([mu, params])
    return params

