#ifndef __AGENT_HPP__
#define __AGENT_HPP__

#include <exception>
#include <limits>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <bitset>

#include <boost/random.hpp>
#include <boost/program_options.hpp>
#include <boost/timer/timer.hpp>
#include <boost/thread/thread.hpp>
#include <boost/ptr_container/ptr_vector.hpp>
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/serialization/map.hpp>
#include <boost/serialization/vector.hpp>

// #include "PhiCTW.hpp"
#include "pipsqueak.hpp"


class Agent;
class ModelUndo;

class PhiBinCTWContextTree;

typedef std::map<unsigned int, action_t> ActionMap;
typedef std::map<action_t, unsigned int> rActionMap;

typedef std::map<unsigned int, reward_t> EnumRewardMap;
typedef std::map<reward_t, unsigned int> RewardEnumMap;

union Converter {uint32_t i; float f;};


class Agent
{
    friend class boost::serialization::access;

    public:
        Agent(size_t id,
            std::vector<reward_t> rewards,
            size_t state_len,
            size_t action_len,
            size_t reward_len,
            size_t horizon,
            float discount_factor,
            bool use_discount,
            float explore_const,
            reward_t maxReward,
            unsigned int actions_c);

        Agent(const std::string &fname);

        bool save(const std::string &fname) const;

        explicit Agent(const Agent &rhs, size_t id);
        Agent &operator=(const Agent &rhs);

        size_t id(void) const;
        size_t horizon(void) const;
        bool useDiscount(void) const;
        float discountFactor(void) const;
        float exploreBias(void) const;
        size_t actionLength(void) const;
        reward_t maxReward(void) const;
        unsigned int numActions(void) const;
        reward_t reward(void) const;
        uint64_t age(void) const;
        action_t selectRandomAction(randgen_t &rng);
        void enumToBits(int enum_, size_t len_, std::vector<symbol_t> &symlist) const;
        int bitsToEnum(const std::vector<symbol_t> &symbols) const;
        // void enumToAction(int enum_, std::vector<symbol_t> &action_symbols) const;
        void agentRevert(ModelUndo &mu);
        size_t modelSize(void);

        void update(const std::vector<symbol_t> &symbols);
        void updateActionSet(std::vector<action_t> actions);
        void updateContext(const std::vector<symbol_t> &context_);
        void updateCurrentContext(const std::vector<symbol_t> &symbols);
        std::vector<symbol_t> getCurrentContext(void);
        void printRewardContexts(void);
        void printStateContexts(void);
        void clearContext(void);
        std::vector<double> predict(const std::vector<symbol_t> &symbols);
        std::vector<symbol_t> genPercept(void);
        void genPerceptAndUpdate(std::vector<symbol_t> &percept);
        reward_t generateRewardSamples(int n);
        void modelRevert(const std::vector<symbol_t> &symbols);
        reward_t decodeReward(std::vector<symbol_t> &percept);
        void decodeState(std::vector<symbol_t> &percept, std::vector<symbol_t> &state_symbols);
        void freeMemory(void);


        template<class Archive>
        void serialize(Archive &ar, const unsigned int version);


    protected:
        size_t m_id;
        size_t m_state_len;
        size_t m_action_len;
        size_t m_reward_len;
        size_t m_horizon;
        float m_discount_factor;
        bool m_use_discount;
        float m_explore_bias;
        size_t m_max_reward;
        unsigned int m_actions_c;
        uint64_t m_age;
        reward_t m_total_reward;

        std::vector<action_t> m_actions;

        EnumRewardMap enum_reward_map;

        void copyAgent(const Agent &rhs);
        unsigned int as_uint(const float x);
        float as_float(const unsigned int x);
        float half_to_float(const unsigned short x);
        unsigned short float_to_half(const float x);
        unsigned short bits_to_half(std::vector<symbol_t> bits);
        std::vector<symbol_t> half_to_bits(const unsigned short x);
        float BitsToFloat(std::vector<symbol_t> bits);

        PhiBinCTWContextTree *reward_ctw;
        PhiBinCTWContextTree *state_ctw;
};

template<class Archive>
inline void Agent::serialize(Archive &ar, const unsigned int version)
{
    ar & m_id;
    ar & m_state_len;
    ar & m_action_len;
    ar & m_reward_len;
    ar & m_horizon;
    ar & m_discount_factor;
    ar & m_use_discount;
    ar & m_explore_bias;
    ar & m_max_reward;
    ar & m_actions_c;
    ar & m_age;
    ar & m_total_reward;
    ar & reward_ctw;
    ar & state_ctw;
}

class ModelUndo
{
    public:
        ModelUndo(const Agent &agent);
        uint64_t age(void) const;
        // size_t historySize(void) const;
        reward_t reward(void) const;

    private:
        // size_t m_history_size;
        uint64_t m_age;
        reward_t m_reward;

};




#endif


/**
 * Arguments to remove
 * 
 * reward_list_t rewards - not used for global agent.
 * 
 * 
 * 
 */









