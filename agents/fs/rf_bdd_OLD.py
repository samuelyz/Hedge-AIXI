import copy
import math
import numpy as np
import operator
import datetime
import time
import itertools
from tqdm import tqdm
from multiprocessing import Pool, Process


class BDD():
    def __init__(self, features, buckets, threshold = 0.7):
        # Static variables
        self.indices            = features
        self.depth              = len(features)
        self.threshold          = threshold
        self.context_reward_map = {}
        self.total_count        = 0
        self.buckets            = {x:0 for x in buckets}
        self.R_counts           = {x:0 for x in buckets}

        # Variables to reset for each reduction
        self.nodes              = set()
        self.parent_list        = {}
        self.child_list         = {}
        self.terminal_label     = {}
        self.change_set         = set()


    # Reset variables used to do reduction for a given target
    def reset_reduction(self):
        self.nodes          = set()
        self.parent_list    = {}
        self.child_list     = {}
        self.terminal_label = {}
        self.change_set     = set()


    # Process data.
    def process_data(self, data):
        for k in data.keys():
            path = "".join(k[i] for i in self.indices)

            if not (path in self.context_reward_map.keys()):
                self.context_reward_map[path] = copy.deepcopy(self.buckets)

            count_table = data[k]
            for key, item in count_table.items():
                self.context_reward_map[path][key] += item
                self.R_counts[key] += item
                self.total_count += item


    def create(self, target):
        # Reset reduction in preparation for new target
        self.reset_reduction()
        
        # Root node has no parents
        self.parent_list[0] = set()

        for k in self.context_reward_map.keys():
            # Generate nodes and edges lying on a given context through the tree
            nodes_list, edge_list = self.from_context_to_index(k)
            # Generate sharpness 'class' label
            label = self.compute_label(k, target)

            # Set leaf node as terminal.
            self.terminal_label[nodes_list[-1]] = label

            # Process parents and child node sets for each node correctly.
            for i in range(self.depth):
                if not nodes_list[i] in self.nodes:
                    self.nodes.add(nodes_list[i])

                edge = edge_list[i]
                
                if nodes_list[i+1] in self.parent_list:
                    self.parent_list[nodes_list[i+1]].add(nodes_list[i])
                else:
                    self.parent_list[nodes_list[i+1]] = set([nodes_list[i]])

                if nodes_list[i] in self.child_list:
                    self.child_list[nodes_list[i]][edge].add(nodes_list[i+1])
                else:
                    self.child_list[nodes_list[i]] = (set(), set())
                    self.child_list[nodes_list[i]][edge].add(nodes_list[i+1])
        
        # Label single child nodes for reduction.
        for node in self.nodes:
            if self.node_children_check(node) == 1:
                self.change_set.add(node)
        

    def reduce(self):
        last_change_set = None
        
        self.merge_terminal()

        while self.change_set != last_change_set:
            last_change_set = frozenset(self.change_set)
            self.check_one_child_node()
            self.check_same_children_nodes()

        reduced_list = set()

        for node in self.nodes:
            if node < (2 ** self.depth - 1):
                reduced_list.add(math.floor(math.log2(node + 1)))
        
        return reduced_list

    def check_one_child_node(self):
        current_change_set = frozenset(self.change_set)
        for node in current_change_set:
            try:
                if self.node_children_check(node) == 1:
                    self.remove_node(node)
            except KeyError as err:
                print(self.indices)
                self.debug_dicts_output()
                print("KeyError: {0}".format(err))
                raise


    def check_same_children_nodes(self):
        _dict = {}
        for node in self.change_set:
            child = (frozenset(self.child_list[node][0]), frozenset(self.child_list[node][1]))
            if child in _dict:
                _dict[child].append(node)
            else:
                _dict[child] = [node]

        for child_set, nodes in _dict.items():
            if len(nodes) > 1:
                target = np.max(nodes)
                for n in nodes:
                    self.merge_nodes(n, target)


    # Compute total number of children nodes.
    def node_children_check(self, node):
        total = len(self.child_list[node][0].union(self.child_list[node][1]))
        return total
    
    # Determine sharpness 'class' label for a given target bucket in a given context.
    def compute_label(self, path, target):
        target_leaf_count = self.context_reward_map[path][target]
        target_total_count = self.R_counts[target]

        comp_leaf_count = np.sum(list(self.context_reward_map[path].values())) - target_leaf_count
        comp_total_count = self.total_count - target_total_count

        w = 0 if (target_leaf_count == 0) else target_leaf_count/target_total_count
        w_c = comp_leaf_count/comp_total_count

        w_norm = w/(w + w_c)

        label = 1 if w_norm > self.threshold else 0

        return label
            
    def from_context_to_index(self, k):
        index = [0]
        int_list = [int(i) for i in k]
        for i in int_list:
            index.append(index[-1] * 2 + 1 + i)
        
        return index, int_list


    def merge_nodes(self, source, target):
        if source == target:
            return

        source_parents = self.parent_list[source]
        self.parent_list[target].update(source_parents)

        if source in self.child_list:
            source_children = self.child_list[source]
            self.parent_list[list(source_children[0])[0]].discard(source)
            self.parent_list[list(source_children[1])[0]].discard(source)

        for p in source_parents:
            if source in self.child_list[p][0]:
                self.child_list[p][0].discard(source)
                self.child_list[p][0].add(target)

            if source in self.child_list[p][1]:
                self.child_list[p][1].discard(source)
                self.child_list[p][1].add(target)

        self.change_set.update(self.parent_list[target])
        self.delete_node(source)

    def delete_node(self, source):
        if source in self.child_list:
            del self.child_list[source]
        if source in self.parent_list:
            del self.parent_list[source]
        if source in self.change_set:
            self.change_set.discard(source)
        if source in self.nodes:
            self.nodes.discard(source)
        if source in self.terminal_label:
            del self.terminal_label[source]


    def merge_terminal(self):
        terminal_sorted = sorted(self.terminal_label.items(), key=operator.itemgetter(1))
        unique, index = np.unique([i[1] for i in terminal_sorted], return_index=True)
        targets = [terminal_sorted[i] for i in index]
            
        for source, val in terminal_sorted:
            for target, class_ in targets:
                if val == class_:
                    self.merge_nodes(source, target)


    def remove_node(self, node):
        assert(len(self.child_list[node][0].union(self.child_list[node][1])) == 1)
        parents = self.parent_list[node]
        child = self.child_list[node][0].union(self.child_list[node][1]).pop()
        
        self.parent_list[child].discard(node)
        self.parent_list[child].update(parents)

        for p in parents:
            nought = node in self.child_list[p][0]
            one = node in self.child_list[p][1]

            if nought:
                self.child_list[p][0].add(child)
                self.child_list[p][0].discard(node)
            if one:
                self.child_list[p][1].add(child)
                self.child_list[p][1].discard(node)
        
        self.change_set.update(parents)
        self.delete_node(node)



class RF_BDD():
    def __init__(self, tree_dict, feature_functions, num_bits, buckets, ntrees = 500, tdepth = 5, threshold = 0.75):
        
        self.feature_functions = feature_functions
        self.num_feature_bits = num_bits # np.sum([len(f) for f in self.feature_functions ])
        self.feature_counts = {x: 0 for x in range(self.num_feature_bits)}
        self.ntrees = ntrees
        self.tdepth = tdepth
        self.buckets = buckets
        self.threshold = threshold
        self.feature_function_name = []
        self.feature_retrieval = []

        self.feature_bit_map = []

        for k in range(len(self.feature_functions)):
            f = self.feature_functions[k]
            for i in range(len(f)):
                self.feature_function_name.append(str(f))
                self.feature_retrieval.append(k)
                self.feature_bit_map.append(i)

        self.trees = []

        # Generate BDD Forest
        # pool = Pool(10)
        # results = pool.map(self.create_tree, itertools.repeat(tree_dict, ntrees))

        # self.trees = results

        for i in tqdm(range(ntrees)):
            # print(f"Tree: {i}")
            BDD_feature_indices = tuple(np.random.choice(self.num_feature_bits, tdepth, replace = False)) # make it hashable
            BDD_tree = BDD(BDD_feature_indices, self.buckets, threshold=self.threshold)

            for i in BDD_feature_indices:
                self.feature_counts[i] += 1

            BDD_tree.process_data(tree_dict)
            self.trees.append(BDD_tree)

    def create_tree(self, tree_dict):
        BDD_feature_indices = tuple(np.random.choice(self.num_feature_bits, self.tdepth, replace = False))
        BDD_tree = BDD(BDD_feature_indices, self.buckets, threshold=self.threshold)
        for i in BDD_feature_indices:
            self.feature_counts[i] += 1
        BDD_tree.process_data(tree_dict)

        return BDD_tree


    def BDD_select(self, bucket, threshold = 0.75):
        feature_votes = {x: 0 for x in range(self.num_feature_bits)}
        
        for tree in self.trees:
            tree.create(bucket)
            features = tree.reduce()  # (bucket)

            for f in features:
                feature_votes[tree.indices[f]] += 1
        
        # Normalise the votes - i.e. see the number of times a predicate was kept
        # relative to the number of times it was sampled overall. 
        for k in feature_votes.keys():
            if self.feature_counts[k] == 0:
                feature_votes[k] = 0
            else:
                feature_votes[k] = feature_votes[k]/self.feature_counts[k]

        f_vote_sorted = sorted(list(feature_votes.items()), key=operator.itemgetter(1), reverse=True)

        ret_indices = []
        for k, v in f_vote_sorted:
            if v >= threshold:
                ret_indices.append((k, v))
            else:
                # f_vote_sorted is sorted so can terminate early.
                break

        return [x[0] for x in ret_indices], [x[1] for x in ret_indices]

    def multi_BDD_select(self, args):
        return self.BDD_select(*args)

    def feature_selection(self, threshold = 0.75, display = True, n_processes = 5): 
        final_set = set()

        if n_processes > 0:
            pool = Pool(n_processes)
            results = pool.map(self.multi_BDD_select, [(x, threshold) for x in self.buckets])
            pool.close()
            for x, y in results:
                final_set.update(x)
        else:
            for bucket in self.buckets:
                indices, vals = self.BDD_select(bucket, threshold = threshold)
                final_set.update(indices)
        
        if display:
            print(f"Final predicate set size: {len(final_set)}")
            for i in sorted(final_set):
                print(f"{self.feature_function_name[i]}, bit number: {self.feature_bit_map[i]}")

        return final_set

    def retrieve_features_bits(self, index_set):
        F = {}

        for i in index_set:
            f_index = self.feature_retrieval[i]
            feature = self.feature_functions[f_index]
            if feature in F:
                F[feature].append(self.feature_bit_map[i])
            else:
                F[feature] = [self.feature_bit_map[i]]

        return F

    def retrieve_features(self, index_set):
        F = set()

        for i in index_set:
            f_index = self.feature_retrieval[i]
            feature = self.feature_functions[f_index]
            F.add(feature)
        return list(F)

class Dummy:

    def __init__(self):
        return


    def add(self, x, y):
        time.sleep(0.5)
        return x+y

    def multi_run(self, args):
        return self.add(*args)
    
    def run(self, X):
        # results = []
        # for x, y in X:
        #     results.append(self.add(x, y))
        pool = Pool(10)
        results = pool.map(self.multi_run, X)
    


if __name__ == "__main__":
    X = Dummy()

    Z = [(x, x+1) for x in range(100)]

    T = datetime.datetime.now()
    X.run(Z)
    print(f"{datetime.datetime.now() - T}")
