#include "agent.hpp"
#include "search.hpp"

#include <stdlib.h>
#include <exception>
#include <limits>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <math.h>
#include <algorithm>

// boost includes
#include <boost/random.hpp>
#include <boost/random/mersenne_twister.hpp>
#include <boost/utility.hpp>
#include <boost/program_options.hpp>
// #include <boost/thread/thread.hpp>
#include <boost/thread.hpp>

static SearchNode *findOrCreateNode(hash_t hash, bool is_chance_node, size_t m_id);
static SearchNode *findNode(hash_t hash, size_t m_id);
static reward_t playout(hash_t &hash, Agent &agent, randgen_t &rng, unsigned int playout_len);
static void initMCTS(void);
// static void destroyNode(SearchNode *n);
// static size_t garbageCollect(SearchNode *tree);


static const size_t MAX_CONTAINERS = 20;
static const uint64_t MinVisitsBeforeExpansion = 1;
static const unsigned int MaxDistanceFromRoot  = 100;


static storage_map_t container;
static SearchNode *gbl_search_root = NULL;
static boost::mutex m_pool_mutex;



SearchNode *NodeStorage::findNode(hash_t hash)
{
    node_pool_t::iterator it = m_pool.find(hash);
    return it != m_pool.end() ? it->second : NULL;
}

SearchNode *NodeStorage::findOrCreateNode(hash_t hash, bool is_chance_node)
{
    node_pool_t::iterator it = m_pool.find(hash);
    if (it != m_pool.end())
    {
        return it->second;
    }
    SearchNode *rval = new SearchNode(hash, is_chance_node);
    m_pool[hash] = rval;
    return rval;
}


void NodeStorage::freeMemory(void)
{
    node_pool_t::iterator it = m_pool.begin();
    for(; it != m_pool.end(); ++it)
    {
        delete it->second;
    }
    m_pool.clear();
}

size_t NodeStorage::size(void)
{
    return m_pool.size();
}


// ----------------------------------------------------------------------------


static SearchNode *findOrCreateNode(hash_t hash, bool is_chance_node, size_t id)
{

    boost::mutex::scoped_lock lock(m_pool_mutex);

    // Get NodeStorage by id
    storage_map_t::iterator it = container.find(id);
    assert(it != container.end());
    NodeStorage *node_map = it->second;

    // FindOrCreate in given NodeStorage
    SearchNode *node = node_map->findOrCreateNode(hash, is_chance_node);

    return node; 
}


static SearchNode *findNode(hash_t hash, size_t id)
{
    boost::mutex::scoped_lock lock(m_pool_mutex);

    // Get NodeStorage by id
    storage_map_t::iterator it = container.find(id);
    assert(it != container.end());
    NodeStorage *node_map = it->second;

    // Find node by hash
    SearchNode *node = node_map->findNode(hash);

    return node;

}



// ----------------------------------------------------------------------------


SearchNode::SearchNode(hash_t hash, bool is_chance_node):
    m_hash(hash),
    m_chance_node(is_chance_node),
    m_mean(0.0),
    m_visits(0)
{}


double SearchNode::expectation(void) const
{
    return m_mean;
}


size_t SearchNode::visits(void) const
{
    return m_visits;
}


bool SearchNode::is_chance_node(void) const
{
    return m_chance_node;
}

hash_t SearchNode::hash(void) const
{
    return m_hash;
}


void SearchNode::set_mean(reward_t reward){
    double vc = double(m_visits);
    double learning_rate = 0.01;
    // m_mean = (1.0-learning_rate) * m_mean + learning_rate * reward;
    m_mean = (m_mean * vc + reward) / (vc + 1.0);
}

void SearchNode::increment_visits(void){
    m_visits++;
}

void SearchNode::update(reward_t reward){
    boost::mutex::scoped_lock lock(m_mutex);
    set_mean(reward);
    increment_visits();
}



reward_t SearchNode::sample(size_t id, Agent &agent, randgen_t &rng, unsigned int dfr)
{
    hash_t prev_context = agent.getCurrentContext();

    if (dfr == agent.horizon())
    {
        if (agent.useDiscount())
        {
            return bestQ(id, agent, rng);
        }
        else
        {
            return 0.0;
        }
    }
    reward_t reward = 0.0;

    if (m_chance_node)
    {
        std::vector<symbol_t> percept;
        std::vector<symbol_t> state;

        hash_t prev_context = agent.getCurrentContext();
        agent.genPerceptAndUpdate(percept);
        reward = agent.decodeReward(percept);
        agent.decodeState(percept, state);

        SearchNode *n = findOrCreateNode(state, false, id);
        if (agent.useDiscount())
        {
            reward += agent.discountFactor() * n->sample(id, agent, rng, dfr + 1);
        }
        else
        {
            reward += n->sample(id, agent, rng, dfr + 1);
        }
        agent.modelRevert(percept);
    }
    else
    {
        m_mutex.lock();
        bool do_playout =
            visits() < MinVisitsBeforeExpansion         ||
            dfr >= MaxDistanceFromRoot;
        if (do_playout)
        {
            m_mutex.unlock();
            if (agent.useDiscount())
            {
                reward = 0.0;
            }
            else
            {
                reward = playout(m_hash, agent, rng, agent.horizon() - dfr);
            }
        }
        else
        {
            unsigned int a = selectAction(id, agent, rng);
            std::vector<symbol_t> action_;

            hash_t new_hash = m_hash;
            std::vector<symbol_t> action_bits;

            agent.enumToBits(int(a), agent.actionLength(), action_bits);
            new_hash.insert(new_hash.end(), action_bits.begin(), action_bits.end());
            
            m_mutex.unlock();

            agent.updateContext(new_hash);
            SearchNode *n = findOrCreateNode(new_hash, true, id);
            reward = n->sample(id, agent, rng, dfr);
            agent.clearContext();
        }
    }

    if (dfr == 0)
    {
        agent.updateContext(prev_context);
    }

    update(reward);
    return reward;
}


double SearchNode::bestQ(size_t id, Agent &agent, randgen_t &rng) const
{
    assert(!m_chance_node);

    double maxQ = 0.0;

    for (action_t a = 0; a < agent.numActions(); a++)
    {
        std::vector<symbol_t> a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        std::vector<symbol_t> context_ = m_hash;
        for(auto x : a_bits)
        {
            context_.push_back(x);
        }
        SearchNode *n = findNode(context_, id);
        if (n != NULL)
        {
            if (n->expectation() > maxQ) maxQ = n->expectation();
        }
    }

    return maxQ;
}


action_t SearchNode::selectAction(size_t id, Agent &agent, randgen_t &rng) const
{
    const double ExploreBias = agent.exploreBias();
    const double UnexploredBias = 1000000000.0;

    assert(!m_chance_node);

    std::vector<double> Q_list;
    std::vector<double> bias_values;

    action_t best_action = 0;
    double best_priority = -std::numeric_limits<double>::infinity();
    double norm_constant = 0.0;
    for (action_t a=0; a < agent.numActions(); a++)
    {
        // ! Check
        std::vector<symbol_t> a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        std::vector<symbol_t> context_ = m_hash;
        context_.insert(context_.end(), a_bits.begin(), a_bits.end());
        
        SearchNode *n = findNode(context_, id);
        assert(n == NULL || n->m_chance_node);

        // double priority, noise = rng() * 0.0001;

        if (n == NULL || n->visits() == 0)
        {
            Q_list.push_back(UnexploredBias);
            bias_values.push_back(0.0);
            // priority = UnexploredBias + noise;
            // std::cout << a << ": Inf, " << noise << "\n";
        }
        else
        {
            double pvisits = double(visits());
            double cvisits = double(n->visits());
            double bias = ExploreBias * std::sqrt((2 * std::log(pvisits)) / cvisits); // std::sqrt(2 * std::log(pvisits) / cvisits)
            bias_values.push_back(bias);

            Q_list.push_back(n->expectation());
            norm_constant += std::abs(n->expectation());

            // priority = n->expectation() + bias + noise;
            // std::cout << a << ": " << priority << " " << n->expectation() << " "<< bias << "\n";
        }
    }

    // std::cout << "\n---\n";
    // printSymbolList(m_hash);
    // std::cout << "\n";

    for (action_t a = 0; a < agent.numActions(); a++)
    {
        double priority = Q_list[a]/norm_constant + bias_values[a] + (rng() * 0.0001);

        // std::cout << a << ": " << priority << " " << Q_list[a]/norm_constant << " "<< bias_values[a] << "\n";

        if (priority > best_priority)
        {
            best_action = a;
            best_priority = priority;
        }
    }
    // std::cout << "\n--\n";

    return best_action;
}


static reward_t playout(hash_t &hash, Agent &agent, randgen_t &rng, unsigned int playout_len)
{
    ModelUndo *mu = new ModelUndo(agent);
    reward_t rval = 0.0;
    // Store percepts that need to be reverted
    std::vector<std::vector<symbol_t>> percepts;

    // Starting state.
    std::vector<symbol_t> state = hash;
    for (unsigned int i = 0; i < playout_len; i++)
    {
        std::vector<symbol_t> percept;
        std::vector<symbol_t> action_;

        action_t a = agent.selectRandomAction(rng);
        agent.enumToBits(a, agent.actionLength(), action_);

        // Construct [s,a] context and insert
        state.insert(state.end(), action_.begin(), action_.end());
        agent.updateContext(state);

        // Clear context
        std::vector<symbol_t>().swap(state);
        
        // Generate new percept
        agent.genPerceptAndUpdate(percept);

        // Get state and push to context for each node.
        agent.decodeState(percept, state);

        // Decode and record generated reward.
        reward_t r = agent.decodeReward(percept);
        rval += r;
        percepts.push_back(percept);
    }

    // Revert updates to the agent class and CTW during playout.
    for (int i = percepts.size() - 1; i >= 0; i--)
    {
        agent.modelRevert(percepts[i]);
    }

    agent.agentRevert(*mu);  
    return rval;
}


// ------------------------------------------------------------

boost::mutex TreeSampler::m_stat_mutex;
uint64_t TreeSampler::m_samples_c = 0;

TreeSampler::TreeSampler(Agent &agent, boost::timer::cpu_timer &timer, size_t sims, size_t mcts_id):
    m_agent(agent),
    m_rng(rand()),
    m_gen(m_rng),
    m_timer(timer),
    m_num_simulations(sims),
    m_search_id(mcts_id)
{

}


void TreeSampler::init(void)
{
    boost::mutex::scoped_lock lock(m_stat_mutex);
    m_samples_c = 0;
}


uint64_t TreeSampler::samples(void)
{
    return m_samples_c;
}



void TreeSampler::operator()(void)
{
    
    try
    {
        do
        {
            {
                boost::mutex::scoped_lock lock(m_stat_mutex);
                if (m_samples_c >= m_num_simulations)
                {
                    break;
                }
                m_samples_c++;
            }
            gbl_search_root->sample(m_search_id, m_agent, m_gen, 0);
        } while(m_samples_c < m_num_simulations);
    }
    catch (OutOfTimeException &)
    {

    }
}


// ------------------------------------------------------------


static void initMCTS()
{
    // for(size_t i = 0; i < MAX_CONTAINERS; i++)
    // {
    //     container[i] = new NodeStorage();
    // }
}


MCTS::MCTS(size_t sims, size_t id):
    mc_simulations(sims),
    m_rng(),
    m_gen(m_rng),
    m_id(id)
{
    container[id] = new NodeStorage();
    // initMCTS();
}


// MCTS::MCTS(size_t sims, const std::string &fname):
//     mc_simulations(sims),
//     m_rng(),
//     m_gen(m_rng)
// {
//     std::ifstream ifs(fname.c_str(), std::ios_base::binary);
//     if (!ifs) throw std::invalid_argument("Could not load MCTS: bad mcts file.\n");
//     boost::archive::binary_iarchive ia(ifs);

//     mcts_pool_t::iterator mcts_it = mcts_node_pool.find(m_id);
//     assert(mcts_it != mcts_node_pool.end());    
//     node_pool_t search_node_pool = (mcts_it->second);

//     search_node_pool.clear();
//     ia >> search_node_pool;
// }


// bool MCTS::save(const std::string &fname) const
// {
//     std::ofstream ofs(fname.c_str(), std::ios_base::binary);
//     if (!ofs) return false;
//     boost::archive::binary_oarchive oa(ofs);

//     mcts_pool_t::iterator mcts_it = mcts_node_pool.find(m_id);
//     assert(mcts_it != mcts_node_pool.end());    
//     node_pool_t search_node_pool = (mcts_it->second);

//     oa << search_node_pool;
//     return true;
// }

std::vector<double> MCTS::allQ(Agent &agent, hash_t hash)
{
    return m_Q_values;
}

std::vector<double> MCTS::visitCounts(void)
{
    return m_visits;
}

std::vector<double> MCTS::foundNode(void)
{
    return m_found;
}


double MCTS::maxQ(Agent &agent, hash_t hash)
{
    std::vector<symbol_t> context_;

    action_t best_action = agent.selectRandomAction(m_gen);
    reward_t best_exp = -std::numeric_limits<reward_t>::infinity();
    bool found = false;

    for (action_t a = 0; a < agent.numActions(); a++)
    {
        std::vector<symbol_t> a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        context_ = hash;
        for(auto x : a_bits)
        {
            context_.push_back(x);
        }

        SearchNode *n = findNode(context_, m_id);

        if (n != NULL)
        {
            double noise = m_gen() * 0.00001;

            reward_t exp = n->expectation() + noise;

            if (exp > best_exp)
            {
                best_exp = n->expectation();
                best_action = a;
                found = true;
            }
        }
    }

    if (!found)
    {
        best_exp = 0.0;
    }
    return best_exp;
}

action_t MCTS::selectBestMCTSAction(Agent &agent, hash_t hash)
{
    std::vector<double> Q_values;
    std::vector<double> visits_m;
    std::vector<double> found_m;
    std::vector<symbol_t> context_;

    action_t best_action = agent.selectRandomAction(m_gen);
    reward_t best_exp = -std::numeric_limits<reward_t>::infinity();
    bool found = false;

    for (action_t a = 0; a < agent.numActions(); a++)
    {
        std::vector<symbol_t> a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        context_ = hash;
        for(auto x : a_bits)
        {
            context_.push_back(x);
        }

        SearchNode *n = findNode(context_, m_id);

        if (n != NULL)
        {
            double noise = m_gen() * 0.00001;

            reward_t exp = n->expectation() + noise;
            Q_values.push_back(exp);
            visits_m.push_back(n->visits());
            found_m.push_back(1);

            if (exp > best_exp)
            {
                best_exp = n->expectation();
                best_action = a;
                found = true;
            }
        }
        else
        {
            Q_values.push_back(0.0);
            visits_m.push_back(0.0);
            found_m.push_back(0);
        }
    }

    m_Q_values = Q_values;
    m_visits = visits_m;
    m_found = found_m;

    if (!found)
    {
        best_action = agent.selectRandomAction(m_gen);
    }
    return best_action;

}



action_t MCTS::search(boost::ptr_vector<Agent> &agents, hash_t hash, size_t n_threads, int reset_)
{
    boost::timer::cpu_timer timer;

    gbl_search_root = findOrCreateNode(hash, false, m_id);

    if (gbl_search_root == NULL)
    {
        throw SearchNodeAllocFailException();
    }

    TreeSampler::init();
    std::vector<TreeSampler *> threadpool(n_threads);
    boost::thread_group threads;

    // std::cout << "Num simulations: " << mc_simulations << "\n";

    for (size_t i = 0; i < n_threads; i++)
    {
        threadpool[i] = new TreeSampler(agents[i], timer, mc_simulations, m_id);
    }

    for(size_t i = 0; i < n_threads; i++)
    {
        threads.create_thread(boost::ref(*threadpool[i]));
    }

    threads.join_all();

    for (size_t i = 0; i < n_threads; i++)
    {
        delete threadpool[i];
    }

    action_t best_action = selectBestMCTSAction(agents[0], hash);


    // NOTE: Deletion example
    // if (reset_)
    // {
    //     assert(false);
    //     mcts_pool_t::iterator mcts_it = mcts_node_pool.find(m_id);
    //     assert(mcts_it != mcts_node_pool.end());
        
    //     node_pool_t search_node_pool = (mcts_it->second);
    //     node_pool_t::iterator it = search_node_pool.begin();
    //     for(; it != search_node_pool.end(); ++it)
    //     {
    //         delete it->second;
    //     }
    //     search_node_pool.clear();
    //     mcts_node_pool.erase(mcts_it);
    // }

    // Ensure searches start from scratch.
    // gbl_search_root = NULL;

    return best_action;

}


void MCTS::freeMemory(void) const
{
    storage_map_t::iterator it = container.find(m_id);
    assert(it != container.end());

    // Erase memory within a NodeStorage
    NodeStorage *ns = it->second;
    ns->freeMemory();

    // Remove NodeStorage variable from global
    container.erase(it);

}

size_t MCTS::size(void)
{
    storage_map_t::iterator it = container.find(m_id);
    assert(it != container.end());
    NodeStorage *ns = it->second;
    return ns->size();
}












