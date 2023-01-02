from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp cimport bool

ctypedef unsigned int uint32_t

cdef extern from "mc_aixi_ctw.cpp":
    pass

cdef extern from "mc_aixi_ctw.hpp":
    cdef enum symbol_t:
        Off, On

    cdef cppclass MC_AIXI_CTW:
        MC_AIXI_CTW(vector[vector[uint32_t]] actions,
                    vector[float] rewards,
                    size_t n,
                    size_t horizon,
                    float discount_factor,
                    bool use_discount,
                    float explore_const,
                    size_t num_factors,
                    vector[size_t] state_len,
                    size_t action_len,
                    size_t reward_len,
                    double maxReward,
                    unsigned int num_actions, 
                    size_t sims) except +

        MC_AIXI_CTW(size_t sims, size_t n, const string fname)

        bool save(const string fname)

        void updateActionSet(vector[vector[uint32_t]] actions)

        void update(const vector[vector[symbol_t]] &symbols)

        void updateContext(const vector[vector[symbol_t]] &symbols)

        void updateCurrentContext(const vector[vector[symbol_t]] &symbols)

        vector[vector[symbol_t]] getCurrentContext()

        double generateRewardSamples(int n)

        vector[double] predict(const vector[vector[symbol_t]] &symbols)

        unsigned int search(vector[symbol_t] &symbols, size_t n_threads, int reset_)

        unsigned int selectBestAction(vector[symbol_t] &symbols)

        void freeMemory()

        unsigned long modelSize()

        unsigned long mctsSize()

        vector[double] allQ(vector[symbol_t] &symbols)

        double maxQ(vector[symbol_t] &symbols)

        double averageQ()
