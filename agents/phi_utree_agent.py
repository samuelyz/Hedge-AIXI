import os
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from agents.agent import PhiAgent


from agents.u_tree.u_tree import UTree, Scheduled_UTree


class Phi_UTree(PhiAgent):

    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        eval_method     = cfg.eval_method
        discount        = cfg.discount
        nsplits         = cfg.nsplits
        num_useful      = cfg.num_useful
        p               = cfg.p
        increment       = cfg.increment

        self.explore_rate = cfg.explore_rate
        self.explore_decay = cfg.explore_decay
        self.base_rate = cfg.base_rate
        
        self.update_t   = cfg.update_t
    
        self.model = Scheduled_UTree(eval_method, nsplits, num_useful, p, increment, discount)
        # self.model = UTree(eval_method, nsplits, discount)

    def encode_reward(self, reward):
        return reward

    def get_state(self, action, obs, reward, info_):
        if action != None:
            self.Abstraction.update_action(action)
        else:
            action = self.random_action() # a bit of a hack.

        self.Abstraction.update_percept(obs, reward, info_)

        # Update the model with new transition. 
        state = self.Abstraction.get_state() 
        t = self.age
        self.model.update(action, state, reward, t)
        self.model.sweep()

        if t > 0 and (t % self.update_t) == 0:
            self.model.add_split()

        return state

    def model_update(self, state, action, next_state, reward):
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

    def predict(self, state, action, next_state, reward):
        return 0.0