#include "agent.hpp"
#include <cassert>
#include <fstream>

#include "search.hpp"
#include "PhiCTW.hpp"

Agent::Agent(size_t id, 
            fac_action_list_t actions,
            reward_list_t rewards,
            std::vector<size_t> state_len,
            size_t action_len,
            size_t reward_len,
            size_t num_factors,
            size_t horizon,
            float discount_factor,
            bool use_discount,
            float explore_const,
            reward_t maxReward,
            unsigned int actions_c)
{
    m_id                    = id;
    m_num_factors           = num_factors;
    m_state_len             = state_len;
    m_action_len            = action_len;
    m_reward_len            = reward_len;
    m_horizon               = horizon;
    m_discount_factor       = discount_factor;
    m_use_discount          = use_discount;
    m_explore_bias          = explore_const;
    m_max_reward            = maxReward;
    m_actions_c             = actions_c;
    m_age                   = 0;
    m_total_reward          = 0;

    // Action maps
    for(unsigned int i = 0; i < actions.size(); i++)
    {
        enum_action_map[i] = actions[i];
        action_enum_map[actions[i]] = i;
    }

    //Reward map
    for (unsigned int i = 0; i < rewards.size(); i++)
    {
        enum_reward_map[i] = rewards[i];
    }

    if (m_num_factors != 1)
    {
        throw std::domain_error("Agent initiated with more factors than 1");
    }

    reward_ctw = new PhiBinCTWContextTree(m_state_len[0], m_action_len, m_reward_len, m_horizon * 4);
    state_ctw  = new PhiBinCTWContextTree(m_state_len[0], m_action_len, m_state_len[0], m_horizon * 4);
}

void Agent::copyAgent(const Agent &rhs)
{
    m_id                 = rhs.m_id;
    m_num_factors        = rhs.m_num_factors;
    m_state_len          = rhs.m_state_len;
    m_action_len         = rhs.m_action_len;
    m_reward_len         = rhs.m_reward_len;
    m_horizon            = rhs.m_horizon;
    m_discount_factor    = rhs.m_discount_factor;
    m_use_discount       = rhs.m_use_discount;
    m_explore_bias       = rhs.m_explore_bias;
    m_max_reward         = rhs.m_max_reward;
    m_actions_c          = rhs.m_actions_c;
    m_age                = rhs.m_age;
    m_total_reward       = rhs.m_total_reward;
    enum_action_map      = rhs.enum_action_map;
    action_enum_map      = rhs.action_enum_map;
    enum_reward_map      = rhs.enum_reward_map;
    reward_ctw           = new PhiBinCTWContextTree(*(rhs.reward_ctw));
    state_ctw           = new PhiBinCTWContextTree(*(rhs.state_ctw));
}

Agent::Agent(const std::string &fname)
{
    std::ifstream ifs(fname.c_str(), std::ios_base::binary);
    if (!ifs) throw std::invalid_argument("Could not load agent: bad agent file.\n");

    boost::archive::binary_iarchive ia(ifs);
    ia >> *this;
}

bool Agent::save(const std::string &fname) const
{
    std::ofstream ofs(fname.c_str(), std::ios_base::binary);
    if (!ofs) return false;
    boost::archive::binary_oarchive oa(ofs);
    oa << *this;

    return true;
}


Agent::Agent(const Agent &rhs, size_t id)
{
    copyAgent(rhs);
    m_id = id;
}

Agent &Agent::operator=(const Agent &rhs)
{
    if (this != boost::addressof(rhs))
    {
        if (reward_ctw != NULL) delete reward_ctw;
        if (state_ctw != NULL) delete state_ctw;
        copyAgent(rhs);
    }

    return *this;
}

size_t Agent::id(void) const
{
    return m_id;
}

size_t Agent::horizon(void) const
{
    return m_horizon;
}

bool Agent::useDiscount(void) const
{
    return m_use_discount;
}

float Agent::discountFactor(void) const
{
    return m_discount_factor;
}

float Agent::exploreBias(void) const
{
    return m_explore_bias;
}

size_t Agent::numFactors(void) const
{
    return m_num_factors;
}

size_t Agent::actionLength(void) const
{
    return std::ceil(std::log2(m_actions_c));
}

reward_t Agent::maxReward(void) const
{
    return m_max_reward;
}

unsigned int Agent::numActions(void) const
{
    return m_actions_c;
}

reward_t Agent::reward(void) const
{
    return m_total_reward;
}

uint64_t Agent::age(void) const
{
    return m_age;
}

action_t Agent::selectRandomAction(randgen_t &rng)
{
    unsigned int rval = static_cast<unsigned int>(rng()*m_actions_c);
    assert(rval >= 0 && rval < m_actions_c);
    return rval;
}

void Agent::enumToBits(int enum_, size_t len_, symbol_list_t &symlist) const
{
    symlist.clear();
    for (unsigned int i=0; i < len_; i++)
    {
        symbol_t sym = (enum_ & (1 << (len_ - i - 1))) ? On : Off;
        symlist.push_back(sym);
    }
}

int Agent::bitsToEnum(const symbol_list_t &symbols) const
{

    int enum_ = 0;

    symbol_list_t symlist = symbols;

    symbol_list_t::const_reverse_iterator it = symlist.rbegin();
    for (unsigned int c = 0; it != symlist.rend(); ++it, c++) {
        if (*it == On) enum_ |= (1 << c);
    }

    return enum_;
}


void Agent::enumToAction(int enum_, fac_symbol_list_t &action_symbols) const
{
    auto a = enum_action_map.find(enum_);
    fac_action_t action_;

    if (a == enum_action_map.end()) return;

    action_ = a->second;
    for(auto a : action_)
    {
        symbol_list_t a_symbols;
        enumToBits(a, m_action_len, a_symbols);
        action_symbols.push_back(a_symbols);
    }
}

void Agent::agentRevert(ModelUndo &mu){
    m_age               = mu.age();
    m_total_reward      = mu.reward();
}


size_t Agent::modelSize(void)
{
    return reward_ctw->size() + state_ctw->size();
}


void Agent::update(const fac_symbol_list_t &symbols)
{
    symbol_list_t state_symbols, reward_symbols;

    for (size_t i = 0; i < symbols[0].size(); i++)
    {
        if (i < m_state_len[0]) state_symbols.push_back(symbols[0][i]);
        else reward_symbols.push_back(symbols[0][i]);
    }

    reward_ctw->update(reward_symbols);
    state_ctw->update(state_symbols);
}

void Agent::updateActionSet(fac_action_list_t actions)
{
    return;
}

void Agent::updateContext(const fac_symbol_list_t &context_)
{
    reward_ctw->updateContext(context_[0]);
    state_ctw->updateContext(context_[0]);
}


void Agent::updateCurrentContext(const fac_symbol_list_t &symbols)
{
    reward_ctw->updateCurrentContext(symbols[0]);
    state_ctw->updateCurrentContext(symbols[0]);
}

fac_symbol_list_t Agent::getCurrentContext(void)
{
    symbol_list_t x = reward_ctw->getCurrentContext();
    fac_symbol_list_t z;
    z.push_back(x);
    return z;
}

void Agent::printContexts(void)
{
    reward_ctw->printContexts();
}

void Agent::clearContext(void)
{
    reward_ctw->clearContext();
    state_ctw->clearContext();
}

std::vector<double> Agent::predict(const fac_symbol_list_t &symbols)
{
    symbol_list_t state_symbols, reward_symbols;
    for (size_t i = 0; i < symbols[0].size(); i++)
    {
        if (i < m_state_len[0]) state_symbols.push_back(symbols[0][i]);
        else reward_symbols.push_back(symbols[0][i]);
    }

    std::vector<double> prob_ = {reward_ctw->predict(reward_symbols), state_ctw->predict(state_symbols)};
    return prob_;
}

// ! CHECK
fac_symbol_list_t Agent::genPercept(void)
{
    fac_symbol_list_t z;
    symbol_list_t x, y;
    x = state_ctw->genRandomSymbols();
    y = reward_ctw->genRandomSymbols();
    x.insert(x.end(), y.begin(), y.end());
    z.push_back(x);
    return z;
}

// ! CHECK
void Agent::genPerceptAndUpdate(fac_symbol_list_t &percept)
{
    symbol_list_t X;
    symbol_list_t Y;
    state_ctw->genPerceptAndUpdate(X);
    reward_ctw->genPerceptAndUpdate(Y);
    X.insert(X.end(), Y.begin(), Y.end());
    percept.push_back(X);
}

reward_t Agent::generateRewardSamples(int n)
{
    reward_t R = 0.0;
    for(int k = 0; k < n; k++)
    {
        fac_symbol_list_t percept_ = genPercept();
        reward_t r_ = decodeReward(percept_);
        R += r_;
    }
    return R;
}

void Agent::modelRevert(const fac_symbol_list_t &symbols)
{
    symbol_list_t state_symbols, reward_symbols;
    for (size_t i = 0; i < symbols[0].size(); i++)
    {
        if (i < m_state_len[0]) state_symbols.push_back(symbols[0][i]);
        else reward_symbols.push_back(symbols[0][i]);
    }

    state_ctw->revert(state_symbols);
    reward_ctw->revert(reward_symbols);
}

unsigned int Agent::as_uint(const float x) {
    return *(unsigned int*)&x;
}
float Agent::as_float(const unsigned int x) {
    return *(float*)&x;
}

float Agent::half_to_float(const unsigned short x) { // IEEE-754 16-bit floating-point format (without infinity): 1-5-10, exp-15, +-131008.0, +-6.1035156E-5, +-5.9604645E-8, 3.311 digits
    const unsigned int e = (x&0x7C00)>>10; // exponent
    const unsigned int m = (x&0x03FF)<<13; // mantissa
    const unsigned int v = as_uint((float)m)>>23; // evil log2 bit hack to count leading zeros in denormalized format
    return as_float((x&0x8000)<<16 | (e!=0)*((e+112)<<23|m) | ((e==0)&(m!=0))*((v-37)<<23|((m<<(150-v))&0x007FE000))); // sign : normalized : denormalized
}

unsigned short Agent::float_to_half(const float x) { // IEEE-754 16-bit floating-point format (without infinity): 1-5-10, exp-15, +-131008.0, +-6.1035156E-5, +-5.9604645E-8, 3.311 digits
    const unsigned int b = as_uint(x)+0x00001000; // round-to-nearest-even: add last bit after truncated mantissa
    const unsigned int e = (b&0x7F800000)>>23; // exponent
    const unsigned int m = b&0x007FFFFF; // mantissa; in line below: 0x007FF000 = 0x00800000-0x00001000 = decimal indicator flag - initial rounding
    return (b&0x80000000)>>16 | (e>112)*((((e-112)<<10)&0x7C00)|m>>13) | ((e<113)&(e>101))*((((0x007FF000+m)>>(125-e))+1)>>1) | (e>143)*0x7FFF; // sign : normalized : denormalized : saturate
}

unsigned short Agent::bits_to_half(symbol_list_t bits)
{
    unsigned short r = 0;
    for (unsigned int c = 0; c < bits.size(); c++)
    {
        if (bits[c] == On)
        {
            r |= (1 << (bits.size() - 1 - c));
        }
    }
    return r;
}

symbol_list_t Agent::half_to_bits(const unsigned short x)
{
    symbol_list_t X;
    for (unsigned int c = 0; c < 16; c++)
    {
        if (x & (1 << (16-1-c)))
        {
            X.push_back(On);
        }
        else{
            X.push_back(Off);
        }
    }
    return X;
}


float Agent::BitsToFloat(symbol_list_t bits)
{
    ushort x = bits_to_half(bits);
    return half_to_float(x);
}

// NOTE: Used in SearchNode::sample and MCTS playout

reward_t Agent::decodeReward(fac_symbol_list_t &percept)
{
    symbol_list_t reward_bits;
    symbol_list_t p_ = percept[0];

    for(size_t j = m_state_len[0]; j < p_.size(); j++)
    {
        reward_bits.push_back(p_[j]);
    }
    // ! Check length of reward_bits is correct?
    unsigned int r = 0;
    size_t N = reward_bits.size();
    for (size_t c = 0; c < N; c++)
    {
        if (reward_bits[c] == On)
        {
            r |= (1 << (N-1-c));
        }
    }

    EnumRewardMap::iterator it = enum_reward_map.find(r);

    if (it != enum_reward_map.end())
    {
        return it->second;
    }
    else
    {
        return 0.0;
    }
}


void Agent::decodeState(fac_symbol_list_t &percept, symbol_list_t &state_symbols)
{
    symbol_list_t p_ = percept[0];

    for(size_t i = 0; i < m_state_len[0]; i++)
    {
        state_symbols.push_back(p_[i]);
    }
}

void Agent::freeMemory(void)
{
    reward_ctw->clear();
    state_ctw->clear();
}


ModelUndo::ModelUndo(const Agent &agent)
{
    m_age           = agent.age();
    m_reward        = agent.reward();
}

uint64_t ModelUndo::age(void) const
{
    return m_age;
}

reward_t ModelUndo::reward(void) const
{
    return m_reward;
}


