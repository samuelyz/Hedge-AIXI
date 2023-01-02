#ifndef __MC_AIXI_CTW_HPP__
#define __MC_AIXI_CTW_HPP__

#include <boost/ptr_container/ptr_vector.hpp>
#include "pipsqueak.hpp"

class MCTS;
class Agent;
// class FactoredAgent;
// class GlobalAgent;

class MC_AIXI_CTW
{
    public:
        MC_AIXI_CTW(fac_action_list_t actions,
                    reward_list_t rewards,
                    size_t n,
                    size_t horizon,
                    float discount_factor,
                    bool use_discount,
                    float explore_const,
                    size_t num_factors,
                    std::vector<size_t> state_len,
                    size_t action_len,
                    size_t reward_len,
                    reward_t maxReward,
                    unsigned int num_actions,
                    size_t sims);

        MC_AIXI_CTW(size_t sims, size_t n, const std::string &fname);

        bool save(const std::string &fname);

        fac_symbol_list_t getCurrentContext(void);
        void updateActionSet(fac_action_list_t actions);
        void update(const fac_symbol_list_t &symbols);
        void updateContext(const fac_symbol_list_t &symbols);
        void updateCurrentContext(const fac_symbol_list_t &symbols);
        std::vector<double> predict(const fac_symbol_list_t &symbols, size_t unit = 0);
        reward_t generateRewardSamples(int n);
        action_t search(hash_t hash_, size_t n_threads, int reset_);
        action_t selectBestAction(hash_t hash_);
        size_t count(void) const;
        double reward(size_t id = 0) const;
        uint64_t age(size_t id = 0) const;
        void freeMemory(void) const;
        size_t modelSize(void);
        size_t mctsSize(void);
        std::vector<double> allQ(hash_t hash_);
        double maxQ(hash_t hash_);
        double averageQ(void);

    private:
        boost::ptr_vector<Agent> m_agents;
        MCTS *mcts;
};


#endif


/**
 * Arguments to remove
 * 
 * rewards
 * is_global
 */