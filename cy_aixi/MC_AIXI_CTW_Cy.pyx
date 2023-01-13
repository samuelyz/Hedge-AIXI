# distutils: language=c++

cimport cython
from MC_AIXI_CTW_h cimport *

cdef class Cy_MC_AIXI_CTW:
    cdef MC_AIXI_CTW *aixi
    cdef bint ptr_owner

    def __cinit__(self):
        self.ptr_owner = False

    def __dealloc__(self):
        self.aixi.freeMemory()
        del self.aixi

    @staticmethod
    cdef Cy_MC_AIXI_CTW from_ptr(MC_AIXI_CTW *_ptr, owner = False):
        cdef Cy_MC_AIXI_CTW wrapper = Cy_MC_AIXI_CTW.__new__(Cy_MC_AIXI_CTW)
        
        wrapper.aixi = _ptr
        wrapper.ptr_owner = owner

        return wrapper

    @staticmethod
    cdef initialise(vector[float] rewards,
                    size_t n,
                    size_t horizon,
                    float discount_factor,
                    bool use_discount,
                    float explore_const,
                    size_t state_len, 
                    size_t action_len,
                    size_t reward_len,
                    double maxReward,
                    unsigned int num_actions,
                    size_t sims):

        _ptr = new MC_AIXI_CTW(rewards,
                               n,
                               horizon,
                               discount_factor,
                               use_discount,
                               explore_const,
                               state_len,
                               action_len,
                               reward_len,
                               maxReward,
                               num_actions,
                               sims)

        return Cy_MC_AIXI_CTW.from_ptr(_ptr, owner = True)

    @staticmethod
    cdef load(size_t sims, size_t n, string fname):
        _ptr = new MC_AIXI_CTW(sims, n, fname)
        return Cy_MC_AIXI_CTW.from_ptr(_ptr, owner = True)

    cdef bool _save(self, string fname):
        return self.aixi.save(fname)

    cdef vector[symbol_t] _getCurrentContext(self):
        return self.aixi.getCurrentContext()

    cdef void _update(self, const vector[symbol_t] &symbols):
        self.aixi.update(symbols)
    
    cdef void _updateContext(self, const vector[symbol_t] &symbols):
        self.aixi.updateContext(symbols)

    cdef void _updateCurrentContext(self, const vector[symbol_t] &symbols):
        self.aixi.updateCurrentContext(symbols)

    cdef vector[double] _predict(self, const vector[symbol_t] &symbols):
        return self.aixi.predict(symbols)

    cdef double _generateRewardSamples(self, int n):
        return self.aixi.generateRewardSamples(n)

    cdef unsigned int _search(self, const vector[symbol_t] &symbols, size_t n_threads, int reset_):
        return self.aixi.search(symbols, n_threads, reset_)

    cdef unsigned int _selectBestAction(self, const vector[symbol_t] &symbols):
        return self.aixi.selectBestAction(symbols)

    cdef unsigned long _modelSize(self):
        return self.aixi.modelSize()

    cdef unsigned long _mctsSize(self):
        return self.aixi.mctsSize()

    cdef vector[double] _allQ(self, const vector[symbol_t] &symbols):
        return self.aixi.allQ(symbols)

    cdef vector[double] _visitCounts(self):
        return self.aixi.visitCounts()

    cdef vector[double] _foundNode(self):
        return self.aixi.foundNode()

    cdef double _maxQ(self, const vector[symbol_t] &symbols):
        return self.aixi.maxQ(symbols)

    cdef double _averageQ(self):
        return self.aixi.averageQ()

    cdef void _freeMemory(self):
        self.aixi.freeMemory()


    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 

    def save(self, fname):
        f_ = fname.encode('utf-8')
        return self._save(f_)

    def getCurrentContext(self):
        symlist = list(self._getCurrentContext())
        return symlist

    def update(self, symbols):
        cdef vector[symbol_t] symlist = symbols
        self._update(symlist)

    def updateContext(self, symbols):
        cdef vector[symbol_t] symlist = symbols
        self._updateContext(symlist)

    def updateCurrentContext(self, symbols):
        cdef vector[symbol_t] symlist = symbols
        self._updateCurrentContext(symlist)

    def predict(self, symbols):
        cdef vector[symbol_t] symlist = symbols
        return self._predict(symlist)

    def generateRewardSamples(self, n):
        return self._generateRewardSamples(n)

    def search(self, state, n_threads, reset_):
        cdef vector[symbol_t] symlist = state
        return self._search(symlist, n_threads, reset_)

    def selectBestAction(self, state):
        cdef vector[symbol_t] symlist = state
        return self._selectBestAction(symlist)

    def modelSize(self):
        return self._modelSize()

    def mctsSize(self):
        return self._mctsSize()

    def allQ(self, state):
        cdef vector[symbol_t] symlist = state
        return self._allQ(symlist)

    def visitCounts(self):
        return self._visitCounts()

    def foundNode(self):
        return self._foundNode()

    def maxQ(self, state):
        cdef vector[symbol_t] symlist = state
        return self._maxQ(symlist)

    def averageQ(self):
        return self._averageQ()

    def freeMemory(self):
        self._freeMemory()

# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 

def MC_AIXI_PCTW(rewards,
                    n,
                    horizon,
                    discount_factor,
                    use_discount,
                    explore_const,
                    state_len,
                    action_len,
                    reward_len,
                    maxReward,
                    num_actions,
                    sims):

    CyAIXI = Cy_MC_AIXI_CTW.initialise(rewards,
                                       n,
                                       horizon,
                                       discount_factor,
                                       use_discount,
                                       explore_const,
                                       state_len,
                                       action_len,
                                       reward_len,
                                       maxReward,
                                       num_actions,
                                       sims)

    return CyAIXI

# def MC_AIXI_PCTW(sims, n, fname):
#     f_ = fname.encode('utf-8')
#     CyAIXI = Cy_MC_AIXI_CTW.load(sims, n, f_)
#     return CyAIXI