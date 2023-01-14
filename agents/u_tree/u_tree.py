from abc import abstractmethod
import os
import time
import copy
import sys
PROJECT_ROOT = os.path.realpath(os.path.join(os.pardir, os.pardir))
sys.path.insert(0, PROJECT_ROOT)
from scipy.stats import kstest
import itertools
import numpy as np

from multiprocessing import Pool

import util

unode_type_enum = util.enum('NodeSplit', 'NodeLeaf', 'NodeFringe')

uNodeSplit = unode_type_enum.NodeSplit
uNodeLeaf = unode_type_enum.NodeLeaf
uNodeFringe = unode_type_enum.NodeFringe

MAX_NODES = 1024
MIN_SPLIT_INSTANCES = 20
MAX_UNODE_INSTANCES = 1000000
P_SIGNIFICANCE = 0.01

def kolmogorov_smirnov_test(F, Fn):
    res = kstest(F, Fn)
    return res.statistic, res.pvalue
    

# (a_{t-1}, s_t, r_t, t)
class Instance:
    def __init__(self, a, s, r, t) -> None:
        self.action = a
        self.state = s
        self.reward = r
        self.t = t

    def __eq__(self, other):
        if self.action == other.action and self.state == other.state and self.reward == other.reward and self.t == other.t:
            return True
        return False

    def __repr__(self) -> str:
        return f"({self.action:2d}, {self.state}, {float(self.reward):4.2f}, {self.t})"

class ActionModel:
    def __init__(self) -> None:
        self.count = 0
        self.reward = 0.0
        self.q_value = 0.0
        self.trans_cnt = {}

    def update(self, reward, idx):
        self.count += 1
        self.reward += reward
        if not (idx in self.trans_cnt):
            self.trans_cnt[idx] = 0
        self.trans_cnt[idx] += 1

    def trans_prob(self, idx):
        if idx in self.trans_cnt:
            return self.trans_cnt[idx]/self.count
        return 0.0

    def reset_model(self):
        self.count = 0
        self.reward = 0.0
        self.trans_cnt = {}

    def __str__(self) -> str:
        msg = f"  count       : {self.count:2d}\n" + \
              f"  reward      : {float(self.reward):4.3f}\n" + \
              f"  q_value     : {float(self.q_value):4.3f}\n" + \
              f"  trans_cnt   : {self.trans_cnt}"
        return msg

class UNode:
    """
        id -> Node id
        type -> type of node
        edx  -> index of state to perform split on.
    """
    def __init__(self, id_, type_, depth, edx, parent, prev_splits = []):
        self.idx = id_
        self.depth = depth
        self.type = type_
        self.prev_splits = prev_splits
        self.path = []
        self.edx = edx
        self.parent = parent
        self.children = {0:None, 1:None}
        self.m_instances = []

        self.action_map = {}

    def allQ(self):
        if not self.action_map:
            return 0.0
        Q_ = []
        for model in self.action_map.values():
            Q_.append(model.q_value)
        return Q_

    def utility(self):
        if not self.action_map:
            return 0.0
        
        Q_ = -1e20
        for model in self.action_map.values():
            Q_ = max(Q_, model.q_value)
        return Q_


    def trans_prob(self, idx, action):
        if action not in self.action_map:
            return 0.0
        return self.action_map[action].trans_prob(idx)

    def expected_reward(self, action):
        if action in self.action_map:
            am = self.action_map[action]
            if am.count > 0:
                return am.reward/am.count
            return 0.0
        return 0.0

    
    def bestAction(self):
        Q_ = -1e20
        best_action = None
        for a, model in self.action_map.items():
            noise = np.random.rand() * 1e-10
            if model.q_value + noise > Q_:
                Q_ = model.q_value + noise
                best_action = a
        return best_action


    def insert(self, instance):
        self.m_instances.append(instance)
        if len(self.m_instances) > MAX_UNODE_INSTANCES:
            self.m_instances.pop(0)

    # NOTE: NodeLeaf will not have edx defined.
    def get_leaf(self, instance, display = False):
        if self.type == uNodeLeaf:
            return self

        assert(uNodeLeaf or self.edx)
        child = self.children[instance.state[self.edx]]

        if display:
            msg = f"{self.idx}, {instance.state}[{self.edx}] = {instance.state[self.edx]} -> {child.idx}"
            print(msg)

        return child.get_leaf(instance, display)


    def update_model(self, action, reward, idx):
        if not (action in self.action_map):
            self.action_map[action] = ActionModel()
        self.action_map[action].update(reward, idx)

    def reset_model(self):
        for x in self.action_map.values():
            x.reset_model()
        # self.action_map = {}

    def value_iteration(self, discount, nodes):
        for a, model in self.action_map.items():
            Q_ = 0.0
            for id in model.trans_cnt.keys():
                assert(nodes[id].type == uNodeLeaf)
                V_ = nodes[id].utility()
                Q_ += self.trans_prob(id, a) * V_
            model.q_value = self.expected_reward(a) + discount * Q_

    def __str__(self) -> str:
        msg = f"ID          : {self.idx}\n" + \
              f"type        : {self.type}\n" + \
              f"Depth       : {self.depth}\n" + \
              f"prev_splits : {self.prev_splits}\n" + \
              f"Path        : {self.path}\n" + \
              f"edx         : {self.edx}\n" + \
              f"parent      : {self.parent.idx if self.parent else None}\n" + \
              f"child 0     : {self.children[0].idx if self.children[0] else None}\n" + \
              f"child 1     : {self.children[1].idx if self.children[1] else None}\n" + \
              f"nInstances  : {len(self.m_instances)}\n"
        a_msg = ""
        for a in self.action_map:
            a_msg += f"action      :{a}\n"
            a_msg += str(self.action_map[a]) + "\n"

        return msg+a_msg

    def __eq__(self, other):
        if self.idx == other.idx:
            return True
        return False


class UTree:
    def __init__(self, eval_method, nsplits, discount_factor, max_splits, max_history = int(1e6)) -> None:
        self.max_history = max_history
        self.max_depth = max_splits
        self.discount    = discount_factor

        self.nsplits = nsplits
        self.splits = list(range(nsplits))

        self.gen_id = itertools.count()

        self.eval_method = eval_method
        id0 = next(self.gen_id)
        self.nodes = {id0:UNode(id0, uNodeLeaf, 0, None, None)}
        self.leaf_nodes = [id0]
        self.history = []

        self.size = 1

    def get_leaf(self, instance, display = False):
        return self.nodes[0].get_leaf(instance, display)

    def get_splits(self, state):
        leaf_node = self.get_leaf(Instance(0, state, 0, -100))
        return leaf_node.prev_splits

    # (a_{t-1}, o_t, r_t, t)
    def update(self, action, obs, reward, t, display = False):        
        if not len(self.history):
            self.history += [Instance(action, obs, reward, t)]
            return

        old_state = self.get_leaf(self.history[-1])
        old_state.insert(Instance(action, obs, reward, t))
        self.history += [Instance(action, obs, reward, t)]

        new_state = self.get_leaf(self.history[-1])
        old_state.update_model(action, reward, new_state.idx)

        if display:
            print(f"Old state: {self.history[-2].state}, {self.history[-2].t} | {old_state.idx}, {old_state.edx}")
            print(f"New state: {self.history[-1].state}, {self.history[-1].t} | {new_state.idx}, {new_state.edx}")

        if len(self.history) > self.max_history:
            self.history.pop(0)


    def sweep(self):
        for idx in self.leaf_nodes:
            self.nodes[idx].value_iteration(self.discount, self.nodes)

        # with Pool(10) as p:
        #     p.map(self.parallel_VI, self.leaf_nodes)

    def parallel_VI(self, idx):
        self.nodes[idx].value_iteration(self.discount, self.nodes)

    # Expand the U-Tree
    def add_split(self):
        """
            - Loop through leaf nodes
                1. Generate Candidate Nodes.
                2. Evaluate Candidate Nodes.
                3. Add significant Candidate Nodes.
        """
        if self.size >= MAX_NODES:
            #print(self.size, MAX_NODES)
            #input("c..")
            return self.size

        for idx in self.leaf_nodes:
            #print(len(self.leaf_nodes), idx)
            node = self.nodes[idx]
            if node.depth < self.max_depth and len(node.m_instances) > MIN_SPLIT_INSTANCES:
                splits = list(set(self.splits).difference(set(node.prev_splits)))
                sp_ = None
                #print(len(splits))
                #input("c..")
                if len(splits) > 0:
                    sp_ = self.evaluate(node, splits)
                if sp_ != None:
                    self.split_node(node, sp_)
                    print(f"split on: {sp_}")
                    break
        return self.size

    def evaluate(self, node, splits):
        if self.eval_method == 'utree':
            sp_ = self.u_tree_evaluate(node, splits)
        elif self.eval_method == 'parss':
            sp_ = self.parss_evaluate(node, splits)
            #print(sp_)
            #input("c..")
        else:
            raise Exception("Evaluation method unknown.")
        return sp_


    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 
    # PARSS based eval.

    def parss_evaluate(self, node, splits):
        candidate_splits = np.random.choice(splits, size=min(50, len(splits)), replace=False)

        max_score = -1e20
        sp_ = None
        for sp in candidate_splits:
            score = self.parss_eval_node_split(node, sp)
            if score > max_score:
                max_score = score
                sp_ = sp

        # Must be a 5% total 'advantage' provided by the split.
        #if max_score > 0.2:    
            # print(f"{sp_}: max score: {max_score:.3f}, {max_score > 0.2}")
        return sp_
        #return None

    def parss_eval_node_split(self, node, sp):
        self.split_node(node, sp)

        n0 = node.children[0]
        n1 = node.children[1]

        # Normalise score to provide a standardised way to measure the advantage gained by splitting
        score = abs(np.mean(n0.allQ()) - n1.utility())
        score +=  abs(np.mean(n1.allQ()) - n0.utility())

        self.unsplit_node(node)
        return score

    def unsplit_node(self, node):
        assert(node.type == uNodeSplit and node.children[0].type == uNodeLeaf and node.children[1].type == uNodeLeaf)

        n0 = node.children[0]
        id0 = n0.idx
        n1 = node.children[1]
        id1 = n1.idx
        assert(len(node.m_instances) == len(n0.m_instances) + len(n1.m_instances) or len(node.m_instances) == len(n0.m_instances) + len(n1.m_instances) + 1)

        self.leaf_nodes.remove(id0)
        self.leaf_nodes.remove(id1)
        del self.nodes[id0]
        del self.nodes[id1]

        self.size = len(self.leaf_nodes)

        node.type = uNodeLeaf
        node.edx = None
        node.children = {0:None, 1:None}
        self.leaf_nodes += [node.idx]

        for un in self.leaf_nodes:
            self.rebuild_model(self.nodes[un], True)

        node.value_iteration(self.discount, self.nodes)


    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 
    # U-Tree based eval.

    def u_tree_evaluate(self, node, splits):
        candidate_splits = np.random.choice(splits, size=min(50, len(splits)), replace=False)
        root_efr = self.EFR_list(node.m_instances)

        children_efr = []
        for sp in candidate_splits:
            res_ = self.evaluate_node_split(node, sp)
            children_efr.append(res_)

        found_ = None
        for i in range(len(children_efr)):
            for j in range(len(children_efr[i])):
                if len(children_efr[i][j]) > 0:
                    d, prob = kolmogorov_smirnov_test(root_efr, children_efr[i][j])
                else:
                    d = 10
                    prob = 1.0
                if prob < P_SIGNIFICANCE:
                    found_ = candidate_splits[i]
                    return found_
        return None

    def evaluate_node_split(self, node, sp):
        n0 = []
        n1 = []
        for instance in node.m_instances:
            if instance.state[sp]:
                n1.append(instance)
            else:
                n0.append(instance)

        efr0 = self.EFR_list(n0, False)
        efr1 = self.EFR_list(n1, False)
        return [efr0, efr1]

    def EFR_list(self, instances, display = False):
        efr_list = []
        for instance in instances:
            efr_list += [self.EFR(instance, display)]
        return efr_list

    def EFR(self, instance, display = False):
        s_ = self.get_leaf(instance)
        am = s_.action_map[s_.bestAction()]

        TV_max = 0.0
        for idx in am.trans_cnt.keys():
            prob = s_.trans_prob(idx, instance.action)
            V_ = self.nodes[idx].utility()
            TV_max += prob * V_
        
        efr_ = instance.reward + self.discount * TV_max

        if display:
            print(f"V({s_.idx}) = {efr_} = {instance.reward} + {self.discount * TV_max}")

        return efr_

    def split_node(self, node, sp_):
        node.type = uNodeSplit
        prev_splits = node.prev_splits + [sp_]
        id0 = next(self.gen_id)
        id1 = next(self.gen_id)
        n0 = UNode(id0, uNodeLeaf, node.depth + 1, None, node, prev_splits)
        n1 = UNode(id1, uNodeLeaf, node.depth + 1, None, node, prev_splits)
        n0.path = node.path + [0]
        n1.path = node.path + [1]
        self.nodes[id0] = n0
        self.nodes[id1] = n1
        self.leaf_nodes += [id0, id1]
        self.leaf_nodes.remove(node.idx)
        self.size = len(self.leaf_nodes)

        # print(prev_splits)

        node.edx = sp_
        node.children[0] = n0
        node.children[1] = n1

        # print(node.idx, node.children[0].idx, node.children[1].idx)
        # input("c..")

        break_flag = False
        break_count = 0

        # Issue: There are nodes assigned to a new leaf node that should not be there.

        for inst in node.m_instances:
            if inst.t == 0:
                continue
            pinst = self.history[inst.t-1]
            state = self.get_leaf(pinst)
            try:
                assert(state.idx == id0 or state.idx == id1), f"Split Node AssertionError: Children node's incorrect {state.idx}."
            except AssertionError as e:
                print(state.idx, id0, id1, node.idx)
                raise(e)
            state.m_instances.append(inst)

        for un in self.leaf_nodes:
            self.rebuild_model(self.nodes[un], True)

        n0.value_iteration(self.discount, self.nodes)
        n1.value_iteration(self.discount, self.nodes)     


    def rebuild_model(self, node, display = False):
        node.reset_model()
        for inst in node.m_instances:
            # assert(inst.t != 0), f"{inst} with t == 0"
            if inst.t == 0:
                continue
            pinst = self.history[inst.t-1]
            fnode = self.get_leaf(pinst)
            assert(fnode.idx == node.idx), f"{fnode.idx}, {node.idx}"
            tnode = self.get_leaf(inst)
            fnode.update_model(inst.action, inst.reward, tnode.idx)

    def nextInstance(self, inst):
        if inst.t+1 < len(self.history):
            if self.history[inst.t+1].t == inst.t + 1:
                return self.history[inst.t+1]
        return None

    def bestAction(self):
        node = self.get_leaf(self.history[-1])
        action = node.bestAction()
        return action

    def get_state(self):
        node = self.get_leaf(self.history[-1])
        return node.idx
        

    def display(self):
        self.ltr_display(self.nodes[0], [])

    def ltr_display(self, node, path):
        if node.type == uNodeLeaf:
            print(node.idx, path)
            return
        
        self.ltr_display(node.children[0], copy.deepcopy(path) + [0])
        self.ltr_display(node.children[1], copy.deepcopy(path) + [1])

    def allQ(self):
        node = self.get_leaf(self.history[-1])
        return node.allQ()

    def get_node(self, id):
        if id in self.nodes:
            return self.nodes[id]
        return None

    def average_Q(self):
        tot_ = 0.0
        count = 0
        for un in self.leaf_nodes:
            node = self.nodes[un]
            tot_ += np.mean(node.allQ())
            count += 1
        return tot_/count

    def search(self):
        pass


class Scheduled_UTree(UTree):

    def __init__(self, eval_method, nsplits, num_useful, p, increment, discount_factor, max_splits, max_history=1000000) -> None:
        super().__init__(eval_method, nsplits, discount_factor, max_splits, max_history)
        
        self.num_useful = num_useful
        self.p = p
        self.increment = increment

    def parss_evaluate(self, node, splits):
        useful_ = list(set(splits) & set(list(range(self.num_useful))))
        remain_ = list(set(splits) ^ set(useful_))
        U = int(self.num_useful * self.p)
        useful_sample = np.random.choice(useful_, size = int(self.num_useful * self.p), replace = False)
        remain_sample = np.random.choice(remain_, size = min(30 - U, len(remain_)) , replace = False)
        candidate_splits = list(useful_sample) + list(remain_sample)

        max_score = -1e20
        sp_ = None
        for sp in candidate_splits:
            score = self.parss_eval_node_split(node, sp)
            if score > max_score:
                max_score = score
                sp_ = sp

        # Must be a 5% total 'advantage' provided by the split.
        #if max_score > 0.2:    
            # print(f"{sp_}: max score: {max_score:.3f}, {max_score > 0.2}")

        self.p = min(1.0, self.p + self.increment)

        return sp_


    def u_tree_evaluate(self, node, splits):
        useful_ = list(set(splits) & set(range(self.num_useful)))
        remain_ = list(set(splits) ^ set(useful_))
        U = int(self.num_useful * self.p)
        useful_sample = np.random.choice(useful_, size = int(self.num_useful * self.p), replace = False)
        remain_sample = np.random.choice(remain_, size = min(30 - U, len(remain_)), replace = False)
        candidate_splits = list(useful_sample) + list(remain_sample)

        root_efr = self.EFR_list(node.m_instances)

        children_efr = []
        for sp in candidate_splits:
            res_ = self.evaluate_node_split(node, sp)
            children_efr.append(res_)

        found_ = None
        for i in range(len(children_efr)):
            for j in range(len(children_efr[i])):
                if len(children_efr[i][j]) > 0:
                    d, prob = kolmogorov_smirnov_test(root_efr, children_efr[i][j])
                else:
                    d = 10
                    prob = 1.0
                if prob < P_SIGNIFICANCE:
                    found_ = candidate_splits[i]
                    return found_

        self.p = min(1.0, self.p + self.increment)
        return None