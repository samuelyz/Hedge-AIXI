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

static SearchNode *findOrCreateNode(hash_t hash, bool is_chance_node);
static SearchNode *findNode(hash_t hash);
static reward_t playout(hash_t &hash, Agent &agent, randgen_t &rng, unsigned int playout_len);
static void initMCTS(void);
// static void destroyNode(SearchNode *n);
// static size_t garbageCollect(SearchNode *tree);


static const uint64_t     MinVisitsBeforeExpansion = 1;
static const unsigned int MaxDistanceFromRoot  = 100;


static node_pool_t search_node_pool;
static SearchNode *gbl_search_root = NULL;
static boost::mutex m_pool_mutex;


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





// TODO
reward_t SearchNode::sample(Agent &agent, randgen_t &rng, unsigned int dfr)
{
    fac_symbol_list_t prev_context = agent.getCurrentContext();

    if (dfr == agent.horizon())
    {
        if (agent.useDiscount())
        {
            return bestQ(agent, rng);
        }
        else
        {
            return 0.0;
        }
    }
    reward_t reward = 0.0;

    if (m_chance_node)
    {
        fac_symbol_list_t percept;
        symbol_list_t state;

        fac_symbol_list_t prev_context = agent.getCurrentContext();

        agent.genPerceptAndUpdate(percept);
        reward = agent.decodeReward(percept);
        agent.decodeState(percept, state);

        SearchNode *n = findOrCreateNode(state, false);
        if (agent.useDiscount())
        {
            reward += agent.discountFactor() * n->sample(agent, rng, dfr + 1);
        }
        else
        {
            reward += n->sample(agent, rng, dfr + 1);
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
            unsigned int a = selectAction(agent, rng);
            fac_symbol_list_t action_;

            symbol_list_t new_hash = m_hash;
            symbol_list_t a_bits;

            agent.enumToBits(int(a), agent.actionLength(), a_bits);
            for(size_t j = 0; j < a_bits.size(); j++)
            {
                new_hash.push_back(a_bits[j]);
            }

            agent.enumToAction(a, action_);
            fac_symbol_list_t context_;

            for(size_t j = 0; j < agent.numFactors(); j++)
            {
                context_.push_back(m_hash);
            }

            m_mutex.unlock();
            for (size_t i = 0; i < context_.size(); i++)
            {
                context_[i].insert(context_[i].end(), action_[i].begin(), action_[i].end());
            }

            agent.updateContext(context_);
            SearchNode *n = findOrCreateNode(new_hash, true);
            reward = n->sample(agent, rng, dfr);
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


double SearchNode::bestQ(Agent &agent, randgen_t &rng) const
{
    assert(!m_chance_node);

    double maxQ = 0.0;

    for (action_t a = 0; a < agent.numActions(); a++)
    {
        symbol_list_t a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        symbol_list_t context_ = m_hash;
        for(auto x : a_bits)
        {
            context_.push_back(x);
        }
        SearchNode *n = findNode(context_);
        if (n != NULL)
        {
            if (n->expectation() > maxQ) maxQ = n->expectation();
        }
    }

    return maxQ;
}


action_t SearchNode::selectAction(Agent &agent, randgen_t &rng) const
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
        symbol_list_t a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        symbol_list_t context_ = m_hash;
        for(auto x : a_bits)
        {
            context_.push_back(x);
        }

        
        SearchNode *n = findNode(context_);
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

// ------------------------------------------------------------

static SearchNode *findOrCreateNode(hash_t hash, bool is_chance_node)
{
    boost::mutex::scoped_lock lock(m_pool_mutex);

    node_pool_t::iterator it = search_node_pool.find(hash);

    if (it != search_node_pool.end())
    {
        // std::cout << "Found\n";
        return it->second;
    }

    // std::cout << "Creating New\n";
    // printSymbolList(hash[0]);
    // std::cout << "~~~\n";
    SearchNode *rval = new SearchNode(hash, is_chance_node);
    search_node_pool[hash] = rval;

    return rval; 
}


static SearchNode *findNode(hash_t hash)
{
    //NOTE: Commenting out provides significant speedup.
    boost::mutex::scoped_lock lock(m_pool_mutex);

    node_pool_t::iterator it = search_node_pool.find(hash);
    return it != search_node_pool.end() ? it->second : NULL;
}



static reward_t playout(hash_t &hash, Agent &agent, randgen_t &rng, unsigned int playout_len)
{
    ModelUndo *mu = new ModelUndo(agent);
    reward_t rval = 0.0;
    // Store percepts that need to be reverted
    std::vector<fac_symbol_list_t> percepts;

    fac_symbol_list_t context_;

    // Push state to context for each factor.
    for(size_t j = 0; j < agent.numFactors(); j++)
    {
        context_.push_back(hash);
    }

    // double discount_ = std::pow(agent.discountFactor(), int(1/(1-agent.discountFactor())) - playout_len);

    for (unsigned int i = 0; i < playout_len; i++)
    {
        symbol_list_t state;
        fac_symbol_list_t percept;
        fac_symbol_list_t action_;

        action_t a = agent.selectRandomAction(rng);
        agent.enumToAction(a, action_);

        // Insert action to each context and update
        for(size_t j = 0; j < context_.size(); j++)
        {
            context_[j].insert(context_[j].end(), action_[j].begin(), action_[j].end());
        }
        agent.updateContext(context_);

        // Clear context
        fac_symbol_list_t().swap(context_);
        
        // Generate new percept
        agent.genPerceptAndUpdate(percept);

        // Get state and push to context for each node.
        agent.decodeState(percept, state);
        for(size_t j = 0; j < agent.numFactors(); j++)
        {
            context_.push_back(state);
        }

        // Decode and record generated reward.
        reward_t r = agent.decodeReward(percept);
        rval += r;
        // rval += discount_ * r;
        percepts.push_back(percept);

        // discount_ = discount_ * agent.discountFactor();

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

TreeSampler::TreeSampler(Agent &agent, boost::timer::cpu_timer &timer, size_t sims):
    m_agent(agent),
    m_rng(rand()),
    m_gen(m_rng),
    m_timer(timer),
    m_num_simulations(sims)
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
            gbl_search_root->sample(m_agent, m_gen, 0);
        } while(m_samples_c < m_num_simulations);
    }
    catch (OutOfTimeException &)
    {

    }
}


// ------------------------------------------------------------


static void initMCTS(void)
{
    return;
}


MCTS::MCTS(size_t sims):
    mc_simulations(sims),
    m_rng(),
    m_gen(m_rng)
{
    initMCTS();
}


MCTS::MCTS(size_t sims, const std::string &fname):
    mc_simulations(sims),
    m_rng(),
    m_gen(m_rng)
{
    std::ifstream ifs(fname.c_str(), std::ios_base::binary);
    if (!ifs) throw std::invalid_argument("Could not load MCTS: bad mcts file.\n");
    boost::archive::binary_iarchive ia(ifs);

    search_node_pool.clear();
    ia >> search_node_pool;
}


bool MCTS::save(const std::string &fname) const
{
    std::ofstream ofs(fname.c_str(), std::ios_base::binary);
    if (!ofs) return false;
    boost::archive::binary_oarchive oa(ofs);

    oa << search_node_pool;
    return true;
}

std::vector<double> MCTS::allQ(Agent &agent, hash_t hash)
{
    return m_Q_values;
}


double MCTS::maxQ(Agent &agent, hash_t hash)
{
    symbol_list_t context_;

    action_t best_action = agent.selectRandomAction(m_gen);
    reward_t best_exp = -std::numeric_limits<reward_t>::infinity();
    bool found = false;

    for (action_t a = 0; a < agent.numActions(); a++)
    {
        symbol_list_t a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        context_ = hash;
        for(auto x : a_bits)
        {
            context_.push_back(x);
        }

        SearchNode *n = findNode(context_);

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
    symbol_list_t context_;

    action_t best_action = agent.selectRandomAction(m_gen);
    reward_t best_exp = -std::numeric_limits<reward_t>::infinity();
    bool found = false;

    // std::cout << "\n--\n";
    // printSymbolList(hash);
    // std::cout << "\n";    

    for (action_t a = 0; a < agent.numActions(); a++)
    {
        symbol_list_t a_bits;
        agent.enumToBits(int(a), agent.actionLength(), a_bits);

        context_ = hash;
        for(auto x : a_bits)
        {
            context_.push_back(x);
        }

        SearchNode *n = findNode(context_);

        if (n != NULL)
        {
            double noise = m_gen() * 0.00001;

            reward_t exp = n->expectation() + noise;
            Q_values.push_back(exp);
            Q_values.push_back(n->visits());

            if (exp > best_exp)
            {
                best_exp = n->expectation();
                best_action = a;
                found = true;
            }
        }
    }

    // 3, 2, 3, 3
    // SearchNode *checker;
    // symbol_list_t state;

    // // 0, 0
    // state = {On, Off, Off, Off, Off, Off, Off, Off, Off, Off, Off};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,0,4,0), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // // 4, 0
    // state = {On, Off, Off, Off, On, On, Off, Off, Off, Off, Off};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((4,0,4,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // // 0, 4
    // state = {On, Off, Off, On, Off, Off, Off, Off, On, Off, Off};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,4,4,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // // 4, 3
    // state = {On, Off, Off, On, On, On, Off, Off, Off, On, On};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((4,3,4,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }





    // Check optimal path visits.
    // context_ = {On, Off, On, Off, Off, Off, On, On, Off, On}; 
    // SearchNode *checker;
    // symbol_list_t state;

    // 1, 0
    // state = {Off, Off, On, Off, Off, On, Off, Off, Off};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((1,0,0,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // std::cout << "\n";

    // // 0,0
    // state = {Off, Off, On, Off, Off, Off, Off}; 
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,0,0,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // std::cout << "\n";

    // // 0,0 picked up
    // state = {On, Off, On, Off, Off, Off, Off};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,0,2,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // std::cout << "\n";

    // // 0, 1
    // state = {On, Off, On, Off, Off, Off, On};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,1,2,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // std::cout << "\n";
    // // 0, 2
    // state = {On, Off, On, Off, Off, On, Off};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,2,2,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // std::cout << "\n";
    // // 0, 3
    // state = {On, Off, On, Off, Off, On, On};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,3,2,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    // std::cout << "\n";
    // // 0, 4
    // state = {On, Off, On, Off, Off, Off, On, Off, Off};
    // for (action_t a = 0; a < agent.numActions(); a++)
    // {
    //     symbol_list_t a_bits;
    //     agent.enumToBits(int(a), agent.actionLength(), a_bits);
    //     context_ = state;

    //     for (auto x : a_bits)
    //     {
    //         context_.push_back(x);
    //     }
    //     checker = findNode(context_);
    //     if (checker != NULL)
    //             std::cout << "Q((0,4,2,1), " << a << ") = " << checker->expectation() << " " << checker->visits() << "\n";
    // }

    m_Q_values = Q_values;

    if (!found)
    {
        best_action = agent.selectRandomAction(m_gen);
    }
    return best_action;

}



action_t MCTS::search(boost::ptr_vector<Agent> &agents, hash_t hash, size_t n_threads, int reset_)
{
    boost::timer::cpu_timer timer;

    // std::cout << hash.size() << "\n\n\n";

    gbl_search_root = findOrCreateNode(hash, false);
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
        threadpool[i] = new TreeSampler(agents[i], timer, mc_simulations);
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


    if (reset_)
    {
        node_pool_t::iterator it = search_node_pool.begin();
        for(; it != search_node_pool.end(); ++it)
        {
            delete it->second;
        }
        search_node_pool.clear();
    }

    return best_action;

}


double MCTS::averageQ(void)
{
    node_pool_t::iterator it = search_node_pool.begin();
    size_t tot_visits = 0;
    double tot_Q = 0.0;
    for(; it != search_node_pool.end(); ++it)
    {
        tot_Q      += (it->second)->expectation();
        tot_visits += (it->second)->visits();
    }

    return tot_Q/double(tot_visits);
}


void MCTS::freeMemory(void) const
{
    node_pool_t::iterator it = search_node_pool.begin();
    for(; it != search_node_pool.end(); ++it)
    {
        delete it->second;
    }
    search_node_pool.clear();
}

size_t MCTS::size(void)
{
    return search_node_pool.size();
}












