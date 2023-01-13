import numpy as np
from abstraction.predicates import Predicate
import util




class IsPassengerLeft(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if self.obs[2] == 4:
            return 0

        if pos[int(self.obs[2])][1] < self.obs[1]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsPassengerLeft"

class IsPassengerRight(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if self.obs[2] == 4:
            return 0

        if pos[int(self.obs[2])][1] > self.obs[1]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsPassengerRight"

class IsPassengerAbove(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if self.obs[2] == 4:
            return 0

        if pos[int(self.obs[2])][0] < self.obs[0]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsPassengerAbove"
    

class IsPassengerBelow(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if self.obs[2] == 4:
            return 0

        if pos[int(self.obs[2])][0] > self.obs[0]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsPassengerBelow"







class IsDestinationLeft(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if pos[int(self.obs[3])][1] < self.obs[1]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsDestinationLeft"

class IsDestinationRight(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if pos[int(self.obs[3])][1] > self.obs[1]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsDestinationRight"

class IsDestinationAbove(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if pos[int(self.obs[3])][0] < self.obs[0]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsDestinationAbove"
    

class IsDestinationBelow(Predicate):

    def __init__(self) -> None:
        self.obs = None
    
    def update_percept(self, obs, reward, info_=None):
        self.obs = obs

    def evaluate(self):
        pos = [(0,0), (0,4), (1,0), (1,3)]

        if pos[int(self.obs[3])][0] > self.obs[0]:
            return 1
        return 0

    def clear(self):
        self.obs = None

    def __repr__(self) -> str:
        return f"IsDestinationBelow"



class PassengerPickedUp(Predicate):

    def __init__(self) -> None:
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        if self.observation[2] == 4:
            return 1
        return 0

    def clear(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"IsPassengerPickedUp"


class PassengerPosition(Predicate):

    def __init__(self, nlocs, N) -> None:
        super().__init__()
        self.observation    = None
        self.N              = N
        self.n_bits         = np.ceil(np.log2(nlocs)).astype(int)
        assert(self.N < self.n_bits)


    def update_percept(self, obs, reward, info_=None):
        self.observation = obs

    def evaluate(self):
        pos = self.observation[2]
        code = util.encode(pos, self.n_bits)
        return code[self.N]

    def reset(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"PassengerPosition({self.N})"


class DestinationPosition(Predicate):

    def __init__(self, nlocs, N) -> None:
        super().__init__()
        self.n_bits         = np.ceil(np.log2(nlocs)).astype(int)
        self.observation    = None
        self.N              = N
        assert(self.N < self.n_bits)

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        pos = self.observation[3]
        code = util.encode(pos, self.n_bits)
        return code[self.N]

    def reset(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"DestinationPosition({self.N})"


class TaxiPosition(Predicate):

    def __init__(self, nrows, ncols, N) -> None:
        super().__init__()
        self.x_bits      = np.ceil(np.log2(nrows)).astype(int)
        self.y_bits      = np.ceil(np.log2(ncols)).astype(int)
        self.N           = N
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        xpos = self.observation[0]
        ypos = self.observation[1]
        code = util.encode(xpos, self.x_bits) + util.encode(ypos, self.y_bits)
        return code[self.N]

    def reset(self):
        self.observation = None
    
    def __repr__(self) -> str:
        return f"TaxiPosition({self.N})"


class TaxiPosition_N(Predicate):
    """
    Position d steps into the past.
    """
    def __init__(self, nrows, ncols, d, N) -> None:
        super().__init__()
        self.x_bits      = np.ceil(np.log2(nrows)).astype(int)
        self.y_bits      = np.ceil(np.log2(ncols)).astype(int)
        self.N           = N
        self.d           = d
        self.history     = []

    def update_percept(self, obs, reward, info_ = None):
        self.history += [obs]

        if len(self.history) > self.d + 10:
            self.history.pop(0)
    
    def evaluate(self):
        if len(self.history) < self.d:
            return 0
        obs = self.history[-self.d]
        xpos = obs[0]
        ypos = obs[1]
        code = util.encode(xpos, self.x_bits) + util.encode(ypos, self.y_bits)
        return code[self.N]

    def reset(self):
        self.history = []

    def __repr__(self) -> str:
        return f"dTaxiPosition({self.N})"

class XPosEven(Predicate):
    
    def __init__(self):
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        xpos = self.observation[0]
        if not (xpos % 2):
            return 1
        return 0

    def reset(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"XPosEven"



class YPosEven(Predicate):

    def __init__(self):
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        ypos = self.observation[1]
        if not (ypos % 2):
            return 1
        return 0

    def reset(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"YPosEven"


class xDistToPassenger(Predicate):

    def __init__(self, N):
        self.N = N
        self.n_bits = 4
        assert(self.N < self.n_bits)
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        if self.observation[2] == 0: #Red
            passenger_pos = (0,0)
        elif self.observation[2] == 1: #Green 
            passenger_pos = (0,4)
        elif self.observation[2] == 2: #Yellow
            passenger_pos = (4,0)
        elif self.observation[2] == 3: #Blue
            passenger_pos = (4,3)
        else: # Picked up
            passenger_pos = (self.observation[0], self.observation[1])

        x_dist = self.observation[0] - passenger_pos[0]
        code = [int(x_dist > 0)]
        code += util.encode(abs(x_dist), 3)

        return code[self.N]

    def reset(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"xDistToPassenger({self.N})"


class yDistToPassenger(Predicate):

    def __init__(self, N):
        self.N = N
        self.n_bits = 4
        assert(self.N < self.n_bits)
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        if self.observation[2] == 0: #Red
            passenger_pos = (0,0)
        elif self.observation[2] == 1: #Green 
            passenger_pos = (0,4)
        elif self.observation[2] == 2: #Yellow
            passenger_pos = (4,0)
        elif self.observation[2] == 3: #Blue
            passenger_pos = (4,3)
        else: # Picked up
            passenger_pos = (self.observation[0], self.observation[1])

        y_dist = self.observation[1] - passenger_pos[1]
        code = [int(y_dist > 0)]
        code += util.encode(abs(y_dist), 3)

        return code[self.N]

    def reset(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"yDistToPassenger({self.N})"


class xDistToDestination(Predicate):
    
    def __init__(self, N) -> None:
        self.N = N
        self.n_bits = 4
        assert(self.N < self.n_bits)
        self.observation = None

    def update_percept(self, obs, reward, info_ = None):
        self.observation = obs

    def evaluate(self):
        if self.observation[3] == 0: #Red
            destination = (0,0)
        elif self.observation[3] == 1: #Green 
            destination = (0,4)
        elif self.observation[3] == 2: #Yellow
            destination = (4,0)
        elif self.observation[3] == 3: #Blue
            destination = (4,3)
        
        x_dist = self.observation[0] - destination[0]

        code = [int(x_dist > 0)]
        code += util.encode(abs(x_dist), 3)
        return code[self.N]

    def reset(self):
        self.observation = None

    def __repr__(self) -> str:
        return f"xDistToDestination({self.N})"


class yDistToDestination(Predicate):
    
    def __init__(self, N) -> None:
        self.N = N
        self.n_bits = 4
        assert(self.N < self.n_bits)
        self.observation = None

    def update_percept(self, obs, reward, info_=None):
        self.observation = obs

    def evaluate(self):
        if self.observation[3] == 0: #Red
            destination = (0,0)
        elif self.observation[3] == 1: #Green 
            destination = (0,4)
        elif self.observation[3] == 2: #Yellow
            destination = (4,0)
        elif self.observation[3] == 3: #Blue
            destination = (4,3)
        
        y_dist = self.observation[1] - destination[1]

        code = [int(y_dist > 0)]
        code += util.encode(abs(y_dist), 3)

        return code[self.N]

    def __repr__(self) -> str:
        return f"yDistToDestination({self.N})"
