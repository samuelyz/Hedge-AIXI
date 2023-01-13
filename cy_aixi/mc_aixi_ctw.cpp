#include "search.hpp"
#include "agent.hpp"
#include "mc_aixi_ctw.hpp"


MC_AIXI_CTW::MC_AIXI_CTW(size_t id,
                         std::vector<reward_t> rewards,
                         size_t n,
                         size_t horizon,
                         float discount_factor,
                         bool use_discount,
                         float explore_const,
                         size_t state_len, 
                         size_t action_len,
                         size_t reward_len,
                         reward_t maxReward,
                         unsigned int num_actions,
                         size_t sims)   
{
    m_id = id;

    for (size_t i=0; i < n; i++)
    {
        m_agents.push_back(new Agent(i, rewards, state_len, action_len, 
                        reward_len, horizon, discount_factor, use_discount, 
                        explore_const, maxReward, num_actions));
    }
    mcts = new MCTS(sims, m_id);
}


// Loading just the CTW.
// MC_AIXI_CTW::MC_AIXI_CTW(size_t sims, size_t n, const std::string &fname)
// {
//     // Process save file name
//     std::string ctw_name = fname;
//     ctw_name.append(".ctw");

//     std::string mcts_name = fname;
//     mcts_name.append(".mcts");

//     // Load agents
//     m_agents.push_back(new Agent(ctw_name));
//     for (size_t i = 1; i < n; i++)
//     {
//         m_agents.push_back(new Agent(m_agents[0], i));
//     }

//     for (auto ai : m_agents)
//     {
//         std::cout << ai.id() << " " << ai.modelSize() << "\n";
//     }

//     // Load MCTS
//     mcts = new MCTS(sims, mcts_name);
// }


bool MC_AIXI_CTW::save(const std::string &fname)
{
    // std::string filename = fname;
    // filename.append(".ctw");
    // bool ctw_save  = m_agents[0].save(filename);


    // filename = fname;
    // filename.append(".mcts");
    // bool mcts_save = mcts->save(filename);
    // return ctw_save && mcts_save;
    return 0;
}



void MC_AIXI_CTW::update(const std::vector<symbol_t> &symbols)
{
    for(size_t i = 0; i < m_agents.size(); i++)
    {
        m_agents[i].update(symbols);
    }
}

// void MC_AIXI_CTW::updateActionSet(fac_action_list_t actions)
// {
//     for (size_t i = 0; i < m_agents.size(); i++){
//         m_agents[i].updateActionSet(actions);
//     }
// }

void MC_AIXI_CTW::updateContext(const std::vector<symbol_t> &symbols)
{
    for (size_t i = 0; i < m_agents.size(); i++){
        m_agents[i].updateContext(symbols);
    }
}

void MC_AIXI_CTW::updateCurrentContext(const std::vector<symbol_t> &symbols)
{
    for(size_t i = 0; i < m_agents.size(); i++)
    {
        m_agents[i].updateCurrentContext(symbols);
    }
}

std::vector<double> MC_AIXI_CTW::predict(const std::vector<symbol_t> &symbols, size_t unit){
    Agent &ai = m_agents[unit];
    return ai.predict(symbols);
}


reward_t MC_AIXI_CTW::generateRewardSamples(int n)
{
    return m_agents[0].generateRewardSamples(n);
}

action_t MC_AIXI_CTW::search(hash_t hash_, size_t n_threads, int reset_){
    action_t action = mcts->search(m_agents, hash_, n_threads, reset_);
    return action;
}

action_t MC_AIXI_CTW::selectBestAction(hash_t hash_)
{
    action_t action = mcts->selectBestMCTSAction(m_agents[0], hash_);
    return action;
}

size_t MC_AIXI_CTW::count(void) const {
    return m_agents.size();
}


double MC_AIXI_CTW::reward(size_t id) const
{
    return m_agents[id].reward();
}

uint64_t MC_AIXI_CTW::age(size_t id) const
{
    return m_agents[id].age();
}


std::vector<symbol_t> MC_AIXI_CTW::getCurrentContext(void)
{
    return m_agents[0].getCurrentContext();
}



void MC_AIXI_CTW::freeMemory(void) const
{
    for (auto a : m_agents)
    {
        a.freeMemory();
    }
    mcts->freeMemory();

    delete mcts;
}


size_t MC_AIXI_CTW::modelSize(void)
{
    return m_agents[0].modelSize();
}

size_t MC_AIXI_CTW::mctsSize(void)
{
    return mcts->size();
}

std::vector<double> MC_AIXI_CTW::allQ(hash_t hash_)
{
    std::vector<double> Q = mcts->allQ(m_agents[0], hash_);
    return Q;
}

std::vector<double> MC_AIXI_CTW::visitCounts(void)
{
    return mcts->visitCounts();
}

std::vector<double> MC_AIXI_CTW::foundNode(void)
{
    return mcts->foundNode();
}

double MC_AIXI_CTW::maxQ(hash_t hash_)
{
    double Q = mcts->maxQ(m_agents[0], hash_);
    return Q;
}