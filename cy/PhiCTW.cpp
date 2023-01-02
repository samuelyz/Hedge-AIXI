#include "PhiCTW.hpp"

#include <vector>
#include <cassert>
#include <stack>
#include <iostream>
#include <cmath>

// boost includes
#include <boost/random.hpp>
#include <boost/random/mersenne_twister.hpp>
#include <boost/utility.hpp>
#include <boost/thread/thread.hpp>


static const symbol_t symbols[] = { Off, On };

// static symbol_t flip(symbol_t sym){
//     return sym == On ? Off : On;
// }

// precompute std::log(0.5)
static const double log_point_five = std::log(0.5);


// ----------------------------------------------------------------------
// CTNode Functions


CTNode::CTNode(void): 
    m_log_prob_est(0.0),
    m_log_prob_weighted(0.0)
{
    m_count[0] = 0;
    m_count[1] = 0;
    m_child[0] = NULL;
    m_child[1] = NULL;
}

/* Krichevski-Trofimov estimated log probability accessor */
weight_t CTNode::logProbEstimated(void) const {
    return m_log_prob_est;
}

weight_t CTNode::logProbWeighted(void) const {
    return m_log_prob_weighted;
}

const CTNode *CTNode::child(symbol_t sym) const{
    return m_child[sym];
}

count_t CTNode::visits(void) const {
    return m_count[Off] + m_count[On];
}

double CTNode:: logKTMul(symbol_t sym) const {
    double kt_mul_numer = double(m_count[sym]) + 0.5;
    double kt_mul_denom = double(visits() + 1);

    return std::log(kt_mul_numer) - std::log(kt_mul_denom);
}

size_t CTNode::size(void) const {
    size_t rval = 1;
    rval += child(Off) ? child(Off)->size() : 0;
    rval += child(On)  ? child(On)->size()  : 0;
    return rval;
}

// ----------------------------------------------------------------------
// PhiCTWContextTree Functions

PhiCTWContextTree::PhiCTWContextTree(size_t depth, int max_history /*=10*/) : 
    m_ctnode_pool(sizeof(CTNode)),
    root(new (m_ctnode_pool.malloc()) CTNode()),
    m_depth(depth),
    max_history(max_history)
{
}

/* Create an empty tree, used only by Boost Serialization */
PhiCTWContextTree::PhiCTWContextTree(void):
m_ctnode_pool(sizeof(CTNode))
{}


PhiCTWContextTree::PhiCTWContextTree(const PhiCTWContextTree &rhs) :
    m_ctnode_pool(sizeof(CTNode)),
    root(copyCT(rhs.root)),
    m_depth(rhs.m_depth),
    max_history(rhs.max_history)   
{
    contexts = rhs.contexts;
    context_nodes = rhs.context_nodes;
    current_context = rhs.current_context;
}

const PhiCTWContextTree &PhiCTWContextTree::operator=(const PhiCTWContextTree  &rhs)
{
    if (this != boost::addressof(rhs))
    {
        m_ctnode_pool.release_memory();
        deleteCT(root);
        contexts        = rhs.contexts;
        context_nodes   = rhs.context_nodes;
        current_context = rhs.current_context;
        root            = copyCT(rhs.root);
        m_depth         = rhs.m_depth;
        max_history     = rhs.max_history;
    }

    return *this;
}


PhiCTWContextTree::~PhiCTWContextTree(void){
    deleteCT(root);
}


CTNode *PhiCTWContextTree::copyCT(CTNode *n){

    if (n == NULL) return NULL;

    CTNode *rval = static_cast<CTNode *>(m_ctnode_pool.malloc());
    assert(rval != NULL);

    *rval = *n;
    rval->m_child[0] = copyCT(n->m_child[0]);
    rval->m_child[1] = copyCT(n->m_child[1]);

    return rval;
}


void PhiCTWContextTree::deleteCT(CTNode *n){

    if (n == NULL) return;

    if (n->m_child[0] != NULL) deleteCT(n->m_child[0]);
    if (n->m_child[1] != NULL) deleteCT(n->m_child[1]);

    m_ctnode_pool.free(n);
}

// TODO:
// Flip the context should be suffix based.
void PhiCTWContextTree::updateContextNodes(const symbol_list_t &context){

    // std::deque<CTNode *>().swap(context_nodes); // Clear elements and free memory.
    context_nodes.clear(); //This is what I want. I just want to remove the reference and not the actual nodes pointed to itself.
    context_nodes.push_back(root);

    CTNode **ctn = &root;
    
    // ! Check
    assert(context.size() == m_depth);

    size_t update_depth = 1;
    for(int i = context.size() - 1; i >= 0; i--)
    {
        ctn = &((*ctn)->m_child[context[i]]);
        if(*ctn == NULL)
        {
            void *p = m_ctnode_pool.malloc();
            assert(p != NULL);
            *ctn = new (p) CTNode();
        }

        context_nodes.push_back(*ctn);

        // update_depth used in Python, unsure if necessary here.
        update_depth += 1;

        if (update_depth > m_depth) break;
    }
}

void PhiCTWContextTree::updateContext(const symbol_list_t &sym_list)
{
    current_context = sym_list;
}


void PhiCTWContextTree::clearContext()
{
    context_t().swap(current_context);
}


void PhiCTWContextTree::update(symbol_t sym, bool debug){
    context_t context_;
    context_ = current_context;
    contexts.push_back(context_);
    context_t().swap(current_context); // Deallocate elements in current_context.
    updateContextNodes(context_);

    if (debug)
    {
        std::cout << "Update\n";
        std::cout << "m_depth: " << m_depth << " ctnodes.size(): " << context_nodes.size() << "\n";
        // printSymbolList(context_);
        for(int i = (int)context_nodes.size() - 1; i >= 0; i--){
            CTNode *n = context_nodes[i];
            std::cout << "node:       " << context_[i] << " " << i << " " << n << " | "<< n->child(Off) << " | " << n->child(On) << " | " << "\n";
            std::cout << "KT probs    " << n->m_log_prob_est << "\n";
            std::cout << "LPW_before: " << n->logProbWeighted() << "\n";
            std::cout << "Weighted?   " << (!n->child(Off)  && !n->child(On)) << "\n";

            if (!(!n->child(Off)  && !n->child(On)))
            {
                double log_prob_on  = n->child(On)  ? n->child(On)->logProbWeighted() : 0.0;
                double log_prob_off = n->child(Off) ? n->child(Off)->logProbWeighted() : 0.0;
                double a, b;
                if (n->logProbEstimated()  >= (log_prob_on  + log_prob_off))
                {
                    a = n->logProbEstimated();
                    b = (log_prob_on  + log_prob_off);
                }
                else
                {
                    a = (log_prob_on  + log_prob_off);
                    b = n->logProbEstimated();  
                }
                double log_one_plus_exp = b - a;
                log_one_plus_exp = std::log(1.0 + std::exp(log_one_plus_exp));

                std::cout << "Calc. LPW:  " << log_point_five + a + log_one_plus_exp << "\n";
            }


            std::cout << "Count:      " << n->m_count[Off] << "  " << n->m_count[On] << "\n";
        }

        std::cout << "---------------------------------------------------\n";

    }


    for(int i = (int)context_nodes.size() - 1; i >= 0; i--){
        CTNode *n = context_nodes[i];
        double log_kt_mul = n->logKTMul(sym); //m_count = [0,0]
        n->m_log_prob_est += log_kt_mul;
        n->m_count[sym]++; //m_count = [1, 0] or [0, 1]

        if (debug)
        {
            std::cout << "node:       " << context_[i] << " " << i << " symbol: " << sym << " " << n << " | "<< n->child(Off) << " | " << n->child(On) << " | " << "\n";
            std::cout << "Updated count:  " << n->m_count[Off] << "  " << n->m_count[On] << "\n";
            std::cout <<  "KT Multiplier: " << log_kt_mul << "\n";
            std::cout << "KT probs:       " << n->m_log_prob_est << "\n";
        }

        if (!n->child(Off)  &&  !n->child(On))
        {
            n->m_log_prob_weighted = n->logProbEstimated();
        }
        else{
            // computes P_w = log{0.5 * [P_kt + P_w0*P_w1]}
            double log_prob_on  = n->child(On)  ? n->child(On)->logProbWeighted() : 0.0;
            double log_prob_off = n->child(Off) ? n->child(Off)->logProbWeighted() : 0.0;

            double  a;
            double  b;

            if (n->logProbEstimated()  >= (log_prob_on  + log_prob_off))
            {
                a = n->logProbEstimated();
                b = (log_prob_on  + log_prob_off);
            }
            else
            {
                a = (log_prob_on  + log_prob_off);
                b = n->logProbEstimated();  
            }

            double log_one_plus_exp = b - a;

            // NOTE: no need to compute the log(1+e^x) if x is large, plus it avoids overflows
            // if (log_one_plus_exp < 100.0)
            // {
            log_one_plus_exp = std::log(1.0 + std::exp(log_one_plus_exp));
            // }

            n->m_log_prob_weighted = log_point_five + a + log_one_plus_exp;

            if (debug)
            {
                std::cout << "breakdown:      " << log_point_five << " " << a << " " << b << " " << b-a << " " << log_one_plus_exp << "\n";
            }

        }

        if (debug)
        {
            std::cout << "LPW after:      " << n->logProbWeighted() << "\n";
        }
    }

    if (debug)
    {
        std::cout << "---------------------------------------------------\n";
    }

    while(contexts.size() > max_history){
        contexts.erase(contexts.begin());
    }

}


symbol_t PhiCTWContextTree::genRandomSymbol(randgen_t &rng)
{
    symbol_t rand_sym = rng() < predict(Off) ? Off : On;

    return rand_sym;

}

symbol_list_t PhiCTWContextTree::getCurrentContext(void)
{
    return current_context;
}

// ! Is this necessary?
void PhiCTWContextTree::updateCurrentContext(const symbol_list_t &sym_list)
{
    for(size_t i = 0; i < sym_list.size(); i++){
        current_context.push_back(sym_list[i]);
    }
}

//  NOTE: Note used if using PhiBinCTW.
// NOTE: Needs current_context.
double PhiCTWContextTree::predict(symbol_t symbol)
{
    double lph = logBlockProbability();
    update(symbol);
    double lpsh = logBlockProbability();

    revert(symbol);

    return std::exp(lpsh - lph);
}


double PhiCTWContextTree::logBlockProbability(void)
{
    return root->logProbWeighted();
}


void PhiCTWContextTree::revert(symbol_t sym, bool debug)
{

    // Grab previous context and the associated contextNodes.
    context_t context_ = contexts.back();
    current_context = context_;
    contexts.pop_back();
    updateContextNodes(context_);

    if (debug) std::cout << "Revert\n";

    for(int i = (int)context_nodes.size() - 1; i >= 0; i--){
        CTNode *ctn = context_nodes[i];

        // Undo the previous KT estimate update.
        ctn->m_count[sym]--; //* MUST Decrement first.
        double log_kt_mul = ctn->logKTMul(sym); //m_count = [1,0]
        ctn->m_log_prob_est -= log_kt_mul;


        if (debug)
        {
            std::cout << "node:       " << context_[i] << " " << i << " symbol: " << sym << " " << ctn << " | "<< ctn->child(Off) << " | " << ctn->child(On) << " | " << "\n";
            std::cout << "Updated count:  " << ctn->m_count[Off] << "  " << ctn->m_count[On] << "\n";
            std::cout <<  "KT Multiplier: " << log_kt_mul << "\n";
            std::cout << "KT probs:       " << ctn->m_log_prob_est << "\n";
        }


        // reclaim memory for any children nodes that now have seen no data
        for (size_t j = 0; j < 2; j++) {
            symbol_t sym_ = symbols[j];

            if (ctn->m_child[sym_] && ctn->m_child[sym_]->visits() == 0) {
                m_ctnode_pool.free(ctn->m_child[sym_]);
                ctn->m_child[sym_] = NULL;
            }
        }

        if (!ctn->child(Off)  &&  !ctn->child(On)){
            ctn->m_log_prob_weighted = ctn->logProbEstimated();
        }
        else{
            // computes P_w = log{0.5 * [P_kt + P_w0*P_w1]}
            double log_prob_on  = ctn->child(On)  ? ctn->child(On)->logProbWeighted() : 0.0;
            double log_prob_off = ctn->child(Off) ? ctn->child(Off)->logProbWeighted() : 0.0;

            double  a;
            double  b;

            if (ctn->logProbEstimated()  >= (log_prob_on  + log_prob_off))
            {
                a = ctn->logProbEstimated();
                b = (log_prob_on  + log_prob_off);
            }
            else
            {
                a = (log_prob_on  + log_prob_off);
                b = ctn->logProbEstimated();  
            }

            double log_one_plus_exp = b - a;

            // NOTE: no need to compute the log(1+e^x) if x is large, plus it avoids overflows
            if (log_one_plus_exp < 100.0)
            {
                log_one_plus_exp = std::log(1.0 + std::exp(log_one_plus_exp));
            }

            ctn->m_log_prob_weighted = log_point_five + a + log_one_plus_exp;

            if (debug)
            {
                std::cout << "breakdown:      " << log_point_five << " " << a << " " << b << " " << b-a << " " << log_one_plus_exp << "\n";
            }

        }

        if (debug)
        {
            std::cout << "LPW after:      " << ctn->logProbWeighted() << "\n";
        }
    }

    if (debug)
    {
        std::cout << "---------------------------------------------------\n";
    }
};


void PhiCTWContextTree::popContextSymbols(int n)
{
    for(int i = 0; i < n; i++)
    {
        current_context.pop_back();
    }
}


void PhiCTWContextTree::clear(void){
    context_t().swap(current_context);
    std::deque<context_t>().swap(contexts);
    std::deque<CTNode *>().swap(context_nodes);
    deleteCT(root);
    root = new (m_ctnode_pool.malloc()) CTNode();
}


size_t PhiCTWContextTree::depth(void) const {
    return m_depth;
}

size_t PhiCTWContextTree::historySize(void) const {
    return contexts.size();
}

size_t PhiCTWContextTree::size(void) const
{
    return root->size();
}


// ----------------------------------------------------------------------
// PhiBinCTWContextTree Functions


PhiBinCTWContextTree::PhiBinCTWContextTree(size_t state_len, size_t action_len, size_t num_factors, int max_history):
state_len(state_len),
action_len(action_len),
num_factors(num_factors)
{
    rgen = new randsrc_t(rand());
    rng = new randgen_t(*rgen);
    m_depth = state_len + action_len;

    for (size_t i = 0; i < num_factors; i++){
        m_cts.push_back(new PhiCTWContextTree(m_depth + i, max_history));
        symbol_list_t initial;
        for(size_t j = 0; j < m_depth; j++){
            initial.push_back(Off);
        }
        m_cts[i].updateContext(initial);
    }
}

PhiBinCTWContextTree::PhiBinCTWContextTree(void)
{
    rgen = new randsrc_t(rand());
    rng = new randgen_t(*rgen);
}


PhiBinCTWContextTree::PhiBinCTWContextTree(const PhiBinCTWContextTree& rhs){
    state_len       = rhs.state_len;
    action_len      = rhs.action_len;
    m_depth         = rhs.m_depth;
    num_factors     = rhs.num_factors;
    m_cts           = rhs.m_cts;
}


const PhiBinCTWContextTree &PhiBinCTWContextTree::operator=(const PhiBinCTWContextTree& rhs){
    if (this != boost::addressof(rhs)) 
    {
        m_cts.clear();
        m_cts           = rhs.m_cts;
        state_len       = rhs.state_len;
        action_len      = rhs.action_len;
        m_depth         = rhs.m_depth;
        num_factors     = rhs.num_factors;
        
    }

    return *this;
}


// !CHECK
void PhiBinCTWContextTree::genPerceptAndUpdate(symbol_list_t &percept)
{
    // Generate percept
    for (size_t i=0; i < num_factors; i++)
    {
        // Store ith ctw's context.
        symbol_list_t context_ = m_cts[i].getCurrentContext();
        
        // Generate a random symbol
        symbol_t sym = m_cts[i].genRandomSymbol(*rng);

        // Update the contexts of the proceeding ctws.
        for (size_t j = i+1; j < num_factors; j++)
        {
            symbol_list_t slist;
            slist.push_back(sym);
            m_cts[j].updateCurrentContext(slist);
        }

        percept.push_back(sym);

        // Replace context with context before updates were made.
        m_cts[i].updateContext(context_);
    }

    // Update binCTW with generated percept.
    update(percept);
}


symbol_list_t PhiBinCTWContextTree::genRandomSymbols(void){
    symbol_list_t symlist;

    // Generate symbols
    for (size_t i = 0; i < num_factors; i++){
        
        // Store ith ctw's context.
        symbol_list_t context_ = m_cts[i].getCurrentContext();

        // Generate ith random symbol.
        symbol_t sym = m_cts[i].genRandomSymbol(*rng);

        // Update the contexts of the proceeding ctws.
        for (size_t j = i+1; j < num_factors; j++)
        {
            symbol_list_t slist;
            slist.push_back(sym);
            m_cts[j].updateCurrentContext(slist);
        }
        symlist.push_back(sym);

        // Replace ith context with context before updates were made.
        m_cts[i].updateContext(context_);
    }
    return symlist;
}


void PhiBinCTWContextTree::update(const symbol_list_t &symbols, bool debug){
    for(size_t i = 0; i < num_factors; i++){
        if (debug && i == 2)
        {
            m_cts[i].update(symbols[i], true);
        }
        else{
            m_cts[i].update(symbols[i], false);
        }

        for (size_t j = i+1; j < num_factors; j++){
            symbol_list_t slist;
            slist.push_back(symbols[i]);
            m_cts[j].updateCurrentContext(slist);
        }
    }
}

// Returns just the [s, a] context, hence only the context of
// the 0th tree.
symbol_list_t PhiBinCTWContextTree::getCurrentContext(void)
{
    return m_cts[0].getCurrentContext();
}

void PhiBinCTWContextTree::printContexts(void)
{
    // for(int i = 0; i < num_factors; i++)
    for(int i = 0; i < 1; i++)
    {
        // printSymbolList(m_cts[i].getCurrentContext());
    }
}


void PhiBinCTWContextTree::updateContext(const symbol_list_t &symbols){
    for(size_t i = 0; i < num_factors; i++){
        m_cts[i].updateContext(symbols);
    }
}


void PhiBinCTWContextTree::updateCurrentContext(const symbol_list_t &sym_list)
{
    for(size_t i = 0; i < num_factors; i++){
        m_cts[i].updateCurrentContext(sym_list);
    }
}

void PhiBinCTWContextTree::clearContext(void)
{
    for (size_t i = 0; i < num_factors; i++){
        m_cts[i].clearContext();
    }
}


double PhiBinCTWContextTree::predict(const symbol_list_t &symbols, bool debug){
    double lph =  logBlockProbability();
    update(symbols, debug);
    double lphs = logBlockProbability();
    revert(symbols, debug);

    // double lphr = logBlockProbability();
    // assert((fabs(lph - lphr) < 1e-13));
    // std::cout << lphs  << " | " << lph << " | " << std::exp(lphs - lph) << "\n~~~~~~~~~~~~~~~~\n\n\n" ;
    return std::exp(lphs - lph);
}


double PhiBinCTWContextTree::logBlockProbability(void){
    double total = 0.0;

    for(size_t i = 0; i < num_factors; i++){
        double temp_ = m_cts[i].logBlockProbability();
        assert(temp_ < 0.0);
        total += temp_;
    }
    return total;
}


void PhiBinCTWContextTree::revert(const symbol_list_t &symbols, bool debug){
    for(size_t i = 0; i < num_factors; i++){
        if (debug && i == 2)
        {
            m_cts[i].revert(symbols[i], true);
        }
        else
        {
            m_cts[i].revert(symbols[i], false);
        }
        m_cts[i].popContextSymbols(i);
    }
}


void PhiBinCTWContextTree::revertMany(std::vector<symbol_list_t> revertList)
{
    for (auto &sym: revertList)
    {
        revert(sym);
    }
}


void PhiBinCTWContextTree::clear(void){
    for (size_t i = 0; i < num_factors; i++){
        m_cts[i].clear();
    }
}


size_t PhiBinCTWContextTree::depth(void) const {
    return m_depth;
}

size_t PhiBinCTWContextTree::historySize(void) const{
    return m_cts[0].historySize();
}


size_t PhiBinCTWContextTree::size(void) const
{
    size_t tot_ = 0;
    for (size_t i = 0; i < m_cts.size(); i++)
    {
        tot_ += m_cts[i].size();
    }
    return tot_;
}


// ----------------------------------------------------------------------
// FacPhiBinCTWContextTree Functions


FacPhiBinCTWContextTree::FacPhiBinCTWContextTree(std::vector<size_t> state_len, size_t action_len, 
size_t reward_len, size_t num_factors, int max_history):
    m_state_lens(state_len),
    m_action_len(action_len),
    m_reward_len(reward_len),
    m_num_factors(num_factors),
    m_max_history(max_history)
{
    for(size_t i = 0; i < m_num_factors; i++)
    {
        m_cts.push_back(new PhiBinCTWContextTree(m_state_lens[i], action_len, 
                        (m_state_lens[i]+m_reward_len), max_history));
    }
}


FacPhiBinCTWContextTree::FacPhiBinCTWContextTree(const FacPhiBinCTWContextTree& rhs)
{
    m_state_lens        = rhs.m_state_lens;
    m_action_len        = rhs.m_action_len;
    m_reward_len       = rhs.m_reward_len;
    m_num_factors       = rhs.m_num_factors;
    m_max_history       = rhs.m_max_history;
    m_cts               = rhs.m_cts;
}

const FacPhiBinCTWContextTree &FacPhiBinCTWContextTree::operator=(const FacPhiBinCTWContextTree& rhs)
{
    if (this != boost::addressof(rhs))
    {
        m_cts.clear();
        m_cts               = rhs.m_cts;
        m_state_lens        = rhs.m_state_lens;
        m_action_len        = rhs.m_action_len;
        m_reward_len       = rhs.m_reward_len;
        m_num_factors       = rhs.m_num_factors;
        m_max_history       = rhs.m_max_history;
    }
    return *this;
}



void FacPhiBinCTWContextTree::genPerceptAndUpdate(fac_symbol_list_t &percept)
{   
    for(size_t i = 0; i < m_num_factors; i++)
    {
        symbol_list_t percept_;
        m_cts[i].genPerceptAndUpdate(percept_);
        percept.push_back(percept_);
    }
}


void FacPhiBinCTWContextTree::genRandomSymbols(fac_symbol_list_t &symbol_list)
{   
    for(size_t i = 0; i < m_num_factors; i++)
    {
        // printSymbolList(m_cts[i].getCurrentContext());
        symbol_list_t syms = m_cts[i].genRandomSymbols();
        // printSymbolList(syms);
        symbol_list.push_back(syms);
    }
}


void FacPhiBinCTWContextTree::update(const fac_symbol_list_t &percept_symbols)
{
    assert(m_num_factors == percept_symbols.size());

    for(size_t i = 0; i < m_num_factors; i++)
    {
        // TODO: Check what's going on in the update step that is fking up the LPW_before.
        // Why is LPW just repeating the KT_prob even though there are child nodes?
        // if (i == 1)
        // {
        //     m_cts[i].update(percept_symbols[i], true);
        // }
        // else{
        //     m_cts[i].update(percept_symbols[i], false);
        // }

        m_cts[i].update(percept_symbols[i], false);

    }
}


void FacPhiBinCTWContextTree::updateContext(const fac_symbol_list_t &symbols)
{
    assert(m_num_factors == symbols.size());

    for(size_t i = 0; i < m_num_factors; i++)
    {
        m_cts[i].updateContext(symbols[i]);
    }
}


void FacPhiBinCTWContextTree::updateCurrentContext(const fac_symbol_list_t &symbols)
{
    assert(m_num_factors == symbols.size());

    for(size_t i = 0; i < symbols.size(); i++)
    {
        m_cts[i].updateCurrentContext(symbols[i]);
    }
}


void FacPhiBinCTWContextTree::clearContext(void)
{
    for(size_t i = 0; i < m_num_factors; i++)
    {
        m_cts[i].clearContext();
    }
}


double FacPhiBinCTWContextTree::predict(const fac_symbol_list_t &symbols)
{
    assert(m_num_factors == symbols.size());
    double lph = logBlockProbability();
    update(symbols);
    double lphs = logBlockProbability();
    revert(symbols);

    assert(fabs(lph - logBlockProbability()) < 1e-13);

    return std::exp(lphs - lph);
}

std::vector<double> FacPhiBinCTWContextTree::factoredPredict(const fac_symbol_list_t &symbols)
{
    assert(m_num_factors == symbols.size());

    double min_ = std::numeric_limits<double>::infinity();
    double max_ = -std::numeric_limits<double>::infinity();

    for(size_t i = 0; i < m_num_factors; i++)
    {
        double prob_ = m_cts[i].predict(symbols[i], false);
   
        if (prob_ < min_)
        {
            min_ = prob_;
        }
        if (prob_ > max_)
        {
            max_ = prob_;
        }
    }

    return {min_, max_};
}


void FacPhiBinCTWContextTree::revert(const fac_symbol_list_t &symbols)
{
    assert(m_num_factors == symbols.size());

    for(size_t i = 0; i < m_num_factors; i++)
    {
        m_cts[i].revert(symbols[i]);
    }
}


double FacPhiBinCTWContextTree::logBlockProbability(void)
{
    double total = 0.0;
    for(size_t i = 0; i < m_num_factors; i++)
    {
        double temp_ = m_cts[i].logBlockProbability();
        total += temp_;
    }
    return total;
}


fac_symbol_list_t FacPhiBinCTWContextTree::getCurrentContext(void)
{
    fac_symbol_list_t out_;

    for(size_t i = 0; i < m_num_factors; i++)
    {
        out_.push_back(m_cts[i].getCurrentContext());
    }

    return out_;
}

void FacPhiBinCTWContextTree::printContexts(void)
{
    for(size_t i = 0; i < m_num_factors; i++)
    {
        std::cout << i << "\n";
        m_cts[i].printContexts();
        std::cout << "~\n";
    }
    std::cout << "==========\n";
}


size_t FacPhiBinCTWContextTree::size(void) const
{
    size_t tot_ = 0;
    for(size_t i = 0; i < m_cts.size(); i++)
    {
        tot_ += m_cts[i].size();
    }
    return tot_;
}


void FacPhiBinCTWContextTree::clear(void)
{
    for(size_t i = 0; i < m_num_factors; i++)
    {
        m_cts[i].clear();
    }
}




