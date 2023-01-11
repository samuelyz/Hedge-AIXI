
import numpy as np
import random
import copy
from attrdict import AttrDict

from abstraction.predicates import *
from abstraction.epidemic_predicates import *
from abstraction.heist_predicates import *
from abstraction.jackpot_predicates import *
from abstraction.rps_predicates import *
from abstraction.taxi_predicates import *

from environments.rps import aRock, aScissors, aPaper, RPS
from environments.custom_taxi import CustomTaxi
from environments.jackpot import MultiplesJackpot

from util import __DEBUG__



def init_epidemic_predicates():
    pass

def init_taxi_predicates(env_cfg):
    env = CustomTaxi(env_cfg)

    predicates = []
    
    action_len = int(np.ceil(np.log2(env.num_actions)))
    # predicates += [ActionBit(i, action_len) for i in range(action_len)]

    predicates += [PassengerPickedUp()]

    nlocs = len(env_cfg.locs)

    for n in range(4):
        predicates += [xDistToPassenger(n), yDistToPassenger(n), xDistToDestination(n), yDistToDestination(n)]
    
    # predicates += [XPosEven(), YPosEven(), YPosEven()]

    # x = env_cfg.nrows; y = env_cfg.ncols
    # for N in range(int(np.ceil(np.log2(x))) + int(np.ceil(np.log2(y)))):
    #     predicates += [TaxiPosition(x, y, N)]
        # for d in range(2, 20):
        #     predicates += [TaxiPosition_N(x, y, d, N)]



    # for n in range(int(np.ceil(np.log2(nlocs)))):
    #     predicates += [PassengerPosition(nlocs+1, n), DestinationPosition(nlocs, n)]

    # pred_list = []
    # for pred in predicates:
    #     for p in np.arange(0.3, 0.6, 0.05):
    #         pred_list += [NoisedPredicate(copy.deepcopy(pred), p)]   
    # predicates += pred_list
    
    
    predicates += [RandomBit() for i in range(100)]

    if __DEBUG__:
        print(f"Num predicates: {len(predicates)}")
        input("c..")

    return predicates

def init_heist_predicates():
    pass

def init_jackpot_predicates(env_cfg):
    env = MultiplesJackpot(env_cfg)

    predicates = []

    predicates += [RandomBit() for i in range(5)]

    for i in range(2, 15):
        predicates += [IsMultiple(i)]

    action_len = int(np.ceil(np.log2(env.num_actions)))
    for i in range(action_len):
        predicates += [ActionBit(i, action_len)]

    return predicates

def init_rps_predicates(env_cfg):
    env = RPS(env_cfg)

    predicates = []

    for o in [aRock]: #, aPaper, aScissors]:
        predicates += [EqualsObs(o)]

    for r in [0]: #env.reward_space:
        predicates += [EqualsReward(r)]

    predicates += [RPSAction(0), RPSAction(1)]

    predicates += [RandomBit() for i in range(10)]

    # pred_list = []
    # for p in np.arange(0.3, 1.0, 0.05):
    #     for f in predicates:
    #         pred_list.append(NoisedPredicate(copy.deepcopy(f), p))
    # predicates += pred_list

    # predicates += [RandomBit() for i in range(3)]

    # random.shuffle(predicates)

    return predicates

def basic_taxi(env_cfg):
    env = CustomTaxi(env_cfg)
    # action_len = int(np.ceil(np.log2(env.num_actions)))
    # predicates = [ActionBit(i, action_len) for i in range(action_len)]

    predicates = [] # [PassengerPickedUp()]
    
    # nlocs = len(env_cfg.locs)
    # for n in range(int(np.ceil(np.log2(nlocs)))):
    #     predicates += [PassengerPosition(nlocs+1, n), DestinationPosition(nlocs, n)]
    
    x = env_cfg.nrows; y = env_cfg.ncols
    for N in range(int(np.ceil(np.log2(x))) + int(np.ceil(np.log2(y)))):
        predicates += [TaxiPosition(x, y, N)]
    
    # for n in range(4):
    #     predicates += [xDistToPassenger(n), yDistToPassenger(n), xDistToDestination(n), yDistToDestination(n)]

    # random.shuffle(predicates)
    return predicates

def basic_rps(env_cfg):
    env = RPS(env_cfg)
    # for o in [aRock, aPaper, aScissors]:
    #     predicates += [EqualsObs(o)]

    # for r in env.reward_space:
    #     predicates += [EqualsReward(r)]

    # predicates += [RPSAction(0), RPSAction(1)]
    # random.shuffle(predicates)
    # return predicates

    predicates = []

    predicates = [EqualsObs(aRock), 
                  EqualsReward(min(env.reward_space)),
                  RPSAction(0),
                  RPSAction(1)]

    return predicates


def basic_heist(env_cfg):
    predicates = [GreaterThan(SuffixObsCount(oArrival, 4), 2), GreaterThan(SuffixObsCount(oArrival, 6), 3)]
    return predicates


def basic_jackpot(env_cfg):
    predicates = []
    for k in [7, 11, 13, 19, 23, 29, 47]:
        predicates += [IsMultiple(k)]
    return predicates


def basic_seir(env_cfg):
    N = env_cfg.N
    predicates = [InfectionRate(list(range(N)), k, 0.1) for k in range(5)]
    
    prev = 0
    for p in np.arange(0.2, 1.02, 0.2):
        bc_set = env_cfg.nodes[math.floor(prev*N) : math.floor(p * N)]
        predicates += [InfectionRate(bc_set, k, 0.1) for k in range(5)]
        prev = p

    return predicates
