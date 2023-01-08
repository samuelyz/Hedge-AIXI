import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from agents.agent import PhiAgent


from agents.u_tree.u_tree import UTree


class Phi_UTree(PhiAgent):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        eval_method = cfg.eval_method
        discount = cfg.discount
        nsplits = self.state_len
    
        self.model = UTree(eval_method, nsplits, discount)

    def encode_reward(self, reward):
        return reward

    def get_state(self, action, obs, reward, info_):
        if action != None:
            a = self.Abstraction.get_action(action)
            self.Abstraction.update_action(a)
        else:
            action = self.random_action() # a bit of a hack.

        self.Abstraction.update_percept((obs, reward, info_))
        self.Abstraction.generate_actions((obs, reward, info_))

        # Update the model with new transition. 
        state = self.Abstraction.get_state() 
        t = self.age
        self.model.update(action, state, reward, t)
        self.model.sweep()

        if t > 0 and (t % 100) == 0:
            self.model.add_split()

        return state

    def model_update(self, action, state, reward):
        self.age += 1

    def policy(self, state):
        if self.rng.random() < self.explore_rate:
            action = self.random_action()
            self.explored = True
        else:
            action = self.model.bestAction()
            self.explored = False
            if not action:
                action = self.random_action()
                self.explored = True
        self.explore_rate = max(self.explore_rate * self.explore_decay, self.base_rate)
        return action

    def predict(self, action, state, reward):
        return 0.0