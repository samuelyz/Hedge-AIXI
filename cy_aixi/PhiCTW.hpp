#ifndef __PHI_CTW_HPP__
#define __PHI_CTW_HPP__

#include <vector>
#include <deque>

// boost includes
#include <boost/random.hpp>
#include <boost/pool/pool.hpp>
#include <boost/serialization/deque.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/function.hpp>
#include <boost/ptr_container/ptr_vector.hpp>
#include <boost/ptr_container/serialize_ptr_vector.hpp>

#include <time.h>

#include "pipsqueak.hpp"


// stores symbol occurrence counts
typedef uint32_t count_t;

// holds context weights
typedef double weight_t;


// stores the agent's history in terms of primitive symbols
// typedef std::vector<symbol_t> context_t;


class CTNode 
{
    friend class boost::serialization::access;
    friend class PhiCTWContextTree;

    public:
        /// log weighted blocked probability
        weight_t logProbWeighted(void) const;

        /// log KT estimated probability
        weight_t logProbEstimated(void) const;

        /// child corresponding to a particular symbol
        const CTNode *child(symbol_t sym) const;

        /// the number of times this context been visited
        count_t visits(void) const;

        /// number of descendents
        size_t size(void) const;

        /// serialization routine
        template<class Archive>
        void serialize(Archive &ar, const unsigned int version);

    private:

        CTNode(void);

        // compute the logarithm of the KT-estimator update multiplier
        double logKTMul(symbol_t sym) const;

        weight_t m_log_prob_est;
        weight_t m_log_prob_weighted;

        // one slot for each symbol
        count_t m_count[2];  // a,b in CTW literature
        CTNode *m_child[2];
};


template<class Archive>
void CTNode::serialize(Archive &ar, const unsigned int version)
{
    ar & m_log_prob_est;
    ar & m_log_prob_weighted;
    ar & m_count;
    ar & m_child;
}



class PhiCTWContextTree
{
    friend class boost::serialization::access;
    friend class PhiBinCTWContextTree;

    public:
        PhiCTWContextTree(size_t depth, int max_history = 100);
        
        explicit PhiCTWContextTree(const PhiCTWContextTree &rhs);

        const PhiCTWContextTree &operator=(const PhiCTWContextTree &rhs);

        ~PhiCTWContextTree(void);

        void update(symbol_t sym, bool debug = false);

        std::vector<symbol_t> getCurrentContext(void);

        void updateContext(const std::vector<symbol_t> &sym_list);

        void clearContext(void);

        void revert(symbol_t sym, bool debug = false);

        void popContextSymbols(int n);

        double predict(symbol_t symbol);

        symbol_t genRandomSymbol(randgen_t &rng);

        void clear(void);

        void freeMemory(void);

        size_t depth(void) const;

        double logBlockProbability(void);

        void updateCurrentContext(const std::vector<symbol_t> &sym_list);

        size_t historySize(void) const;

        size_t size(void) const;

        /// serialization routine
        template<class Archive>
        void serialize(Archive &ar, const unsigned int version);

    private:
        PhiCTWContextTree(void);

        void updateContextNodes(const std::vector<symbol_t> &context);

        void deleteCT(CTNode *root);

        CTNode *copyCT(CTNode *root);

        boost::pool<> m_ctnode_pool;
        // boost::function<void (context_t&)> m_context_functor;

        std::deque<context_t> contexts;
        std::deque<CTNode *>  context_nodes;
        context_t current_context;
        CTNode *root;
        size_t m_depth;
        size_t max_history;
};

// ? No need to archive the ctnode_pool
template<class Archive>
void PhiCTWContextTree::serialize(Archive &ar, const unsigned int version)
{
    ar & max_history;
    ar & root;
    ar & m_depth;
}

class PhiBinCTWContextTree
{
    friend class boost::serialization::access;
    friend class Agent;

    public:
        //num_factors here = [s,r].size()
        PhiBinCTWContextTree(size_t state_len, size_t action_len, size_t num_factors, int max_history);

        explicit PhiBinCTWContextTree(const PhiBinCTWContextTree& rhs);

        const PhiBinCTWContextTree& operator=(const PhiBinCTWContextTree& rhs);

        void genPerceptAndUpdate(std::vector<symbol_t> &percept); //TODO
        // TODO: make sure ^ updates context with state.
        // Done.

        std::vector<symbol_t> genRandomSymbols(void);

        void update(const std::vector<symbol_t> &symbols, bool debug = false);

        void updateContext(const std::vector<symbol_t> &symbols);
        
        void updateCurrentContext(const std::vector<symbol_t> &sym_list);

        void clearContext(void);

        double predict(const std::vector<symbol_t> &symbols, bool debug = false);

        void revert(const std::vector<symbol_t> &symbols, bool debug = false); 
         
        void revertMany(std::vector<std::vector<symbol_t>> revertList);

        double logBlockProbability(void);

        std::vector<symbol_t> getCurrentContext(void);

        void printContexts(void);

        void clear(void);

        void freeMemory(void);

        size_t depth(void) const;

        size_t historySize(void) const;

        size_t size(void) const;

        /// serialization routine
        template<class Archive>
        void serialize(Archive &ar, const unsigned int version);

    private:
        /* Used only by boost serialization library*/
        PhiBinCTWContextTree(void);

        randsrc_t *rgen;
        randgen_t *rng;

        boost::ptr_vector<PhiCTWContextTree> m_cts;
        size_t state_len;
        size_t action_len;
        size_t m_depth;
        size_t num_factors;

};

template<class Archive>
void PhiBinCTWContextTree::serialize(Archive &ar, const unsigned int version)
{
    // ar & rgen;
    // ar & rng;
    ar & m_depth;
    ar & m_cts;
    ar & state_len;
    ar & action_len;
    ar & m_depth;
    ar & num_factors;
}




























class CTWUndo
{
    public:
        CTWUndo(const PhiBinCTWContextTree &cts);
        void revert(PhiBinCTWContextTree &cts);
};






#endif
