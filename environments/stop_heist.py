import os
import sys
import gymnasium as gym

sys.path.insert(0, os.getcwd())

from gymnasium import spaces

from environments.hawkes_process import simulator
import util


obs_enum = util.enum('NoArrival', 'Arrival', 'Heist')
action_enum = util.enum('DoNothing', 'StopSuspect')

aDoNothing = action_enum.DoNothing
aStopSuspect = action_enum.StopSuspect

action_text = {aDoNothing:'DoNothing', aStopSuspect:'StopSuspect'}

oNoArrival = obs_enum.NoArrival
oArrival = obs_enum.Arrival
oHeist = obs_enum.Heist

obs_text = {oNoArrival:'NoArrival', oArrival:'Arrival', oHeist:'Heist'}


class StopHeist(gym.Env):
    """
        An idealised model of a bank heist. The agent takes the role of the
        security team. At any given time step, a known suspect arrives at the
        bank. If the suspect arrives, they may decide to rob the bank. There are
        n scenarios:

        - StopSuspect and Heist on Arrival      -> 100.
        - StopSuspect and no Heist on Arrival   -> -1
        - StopSuspect and NoArrival             -> -10
        - DoNothing and NoArrival                 -> 0
        - DoNothing and No Heist on Arrival       -> 0
        - DoNothing and Heist on Arrival          -> -100

        The chance of a Heist is modelled as a function of the robber's arrival.
        Every time the robber arrives to inspect the bank, the probability of
        performing the Heist increases by 0.1. At every time step, the 
        probability of Heist decays by a decay factor. Thus, frequent visits
        result in a higher probability of the Heist being performed. Once the
        Heist probability p_H surpasses a threshold, the robber will perform the 
        Heist w.p. p_H.

        The robber's arrivals are modelled by a Hawkes process. A Hawkes process
        is a self-exciting process, i.e. arrivals in recent history result in a
        greater chance of arrivals occurring at the next time step. Note some
        small tricks are made to discretize the arrival times.

    """
    def __init__(self, cfg) -> None:
        super().__init__()

        self.episode_length     = cfg.episode_length
        self.parameters         = {'mu':cfg.mu,
                                   'alpha': cfg.alpha,
                                   'beta': cfg.beta
                                  }
        self.decay              = cfg.decay
        self.threshold          = cfg.threshold

        self.model              = None
        self.T                  = None
        self.prob               = 0.0
        self.t                  = None
        
        self.num_actions        = 2
        self.action_space       = spaces.Discrete(2)
        self.observation_space  = spaces.Discrete(3)
        self.reward_space       = [-10, -1, 0, 10]

        self.obs    = None
        self.reward = None
        self.action = None
        self.done   = False
        self.trunc  = False

    def step(self, action):
        self.action = action
        obs = self._step_model()

        done = trunc = False

        if action == aStopSuspect and obs == oHeist:
            reward = self.reward_space[3] #100
            done = True
        elif action == aStopSuspect and obs == oArrival:
            reward = self.reward_space[1]# -1
        elif action == aStopSuspect and obs == oNoArrival:
            reward = self.reward_space[1] # -1
        elif action == aDoNothing and obs == oHeist:
            reward = self.reward_space[0] # -100
            done = True
        else:
            reward = self.reward_space[2]

        self.t += 1
        if self.t > self.episode_length:
            trunc = True

        self.obs    = obs
        self.reward = reward
        self.action = action
        self.done   = done
        self.trunc  = trunc

        return obs, reward, done, trunc, None

    def _step_model(self):
        self.prob *= self.decay

        if self.t in self.T:
            if self.np_random.random() < self.prob and self.prob > self.threshold:
                obs = oHeist
            else:
                obs = oArrival
            self.prob += 0.1
        else:
            obs = oNoArrival

        return obs

    def reset(self):
        self.model = simulator()
        self.model.set_kernel('exp')
        self.model.set_baseline('const')
        self.model.set_parameter(self.parameters)

        self.T, _ = self.model.simulate([0, self.episode_length])
        self.prob = 0.0
        self.t = 0
        self.obs = self.obs if self.done else oNoArrival
        self.reward = self.reward if self.done else self.reward_space[2]
        self.action = None
        
        return self.obs, None

    def action_text(self, action):
        return action_text[action]

    def obs_text(self, obs):
        return obs_text[obs]