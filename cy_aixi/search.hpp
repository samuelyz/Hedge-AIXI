#ifndef __SEARCH_HPP__
#define __SEARCH_HPP__

#include <exception>
#include <limits>
#include <cstdlib>
#include <cmath>
#include <vector>

#include <boost/random.hpp>
// #include <boost/program_options.hpp>
#include <boost/timer/timer.hpp>
#include <boost/thread/thread.hpp>
#include <boost/ptr_container/ptr_vector.hpp>

#include "pipsqueak.hpp"
#include "agent.hpp"

class SearchNode;
class MCTS;
class TreeSampler;


typedef std::map<hash_t, SearchNode *> node_pool_t;

const boost::timer::nanosecond_type oneSecond(1000000000LL);

class SearchNode
{
    friend class boost::serialization::access;

    public:
        SearchNode(hash_t  hash, bool is_chance_node);
        void set_mean(reward_t reward);
        void increment_visits(void);
        double bestQ(Agent &agent, randgen_t &rng) const;
        action_t selectAction(Agent &agent, randgen_t &rng) const;
        double expectation(void) const;
        size_t visits(void) const;
        bool is_chance_node(void) const;
        hash_t hash(void) const;

        reward_t sample(Agent &agent, randgen_t &rng, unsigned int dfr);

        void update(reward_t reward);
        void lock(void);
        void unlock(void);

        template<class Archive>
        void serialize(Archive &ar, const unsigned int version);

    private:

        SearchNode(){};

        hash_t m_hash;
        bool m_chance_node;
        double m_mean;
        size_t m_visits;

        mutable boost::mutex m_mutex; // ? Need to be serialized?
};

template<class Archive>
inline void SearchNode::serialize(Archive &ar, const unsigned int version)
{
    ar & m_hash;
    ar & m_chance_node;
    ar & m_mean;
    ar & m_visits;
}


class MCTS
{
    public:
        MCTS(size_t sims);

        // This constructor constructs node map from file.
        MCTS(size_t sims, const std::string &fname);
        
        action_t search(boost::ptr_vector<Agent> &agents, hash_t hash, size_t n_threads, int reset_);
        action_t selectBestMCTSAction(Agent &agent, hash_t hash);
        size_t size(void);
        void freeMemory(void) const;
        bool save(const std::string &fname) const;
        std::vector<double> allQ(Agent &agent, hash_t hash);
        std::vector<double> visitCounts(void);
        std::vector<double> foundNode(void);
        double maxQ(Agent &agent, hash_t hash);
        double averageQ(void);

    private:
        size_t mc_simulations;
        std::vector<double> m_Q_values;
        std::vector<double> m_visits;
        std::vector<double> m_found;
        randsrc_t m_rng;
        randgen_t m_gen;
};



class TreeSampler
{
    public:
        TreeSampler(Agent &agent, boost::timer::cpu_timer &timer, size_t sims);

        static void init(void);

        static uint64_t samples(void);

        void operator()(void);

    private:
        Agent &m_agent;
        randsrc_t m_rng;
        randgen_t m_gen;
        boost::timer::cpu_timer &m_timer;
        size_t m_num_simulations;
        SearchNode *m_root;

        static boost::mutex m_stat_mutex;
        static uint64_t m_samples_c;

};



























#endif