import sys,time,datetime,copy,subprocess,itertools,pickle,warnings,numbers

import numpy as np
import scipy as sp
from matplotlib import pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec

from scipy.special import gamma,digamma


try:
    import pyximport; pyximport.install(setup_args={'include_dirs': np.get_include()},language_level=2)
    from .Hawkes_C import LG_kernel_SUM_exp_cython, LG_kernel_SUM_pow_cython, preprocess_data_nonpara_cython
    cython_import = True
    #print("cython mode")
except:
    cython_import = False
    #print("failed to import cython: use python mode")


##########################################################################################################
## class
##########################################################################################################
class base_class:

    ### initialize
    def set_kernel(self,type,**kwargs):
        kernel_class = {'exp':kernel_exp}
        self.kernel = kernel_class[type](**kwargs)
        return self

    def set_baseline(self,type,**kwargs):
        baseline_class = {'const':baseline_const}
        self.baseline = baseline_class[type](**kwargs)
        return self

    def set_parameter(self,para):
        self.para = para
        self.baseline.set_parameter(para)
        self.kernel.set_parameter(para)
        return self

    def set_data(self,Data,itv):
        st,en = itv
        T = Data['T']
        T = T[ (st<T) & (T<en) ]
        Data = {'T':T}
        self.Data = Data
        self.itv = itv
        self.baseline.set_data(Data,itv)
        self.kernel.set_data(Data,itv)
        return self

    def set_itv(self,itv):
        self.itv = itv
        self.baseline.set_itv(itv)
        self.kernel.set_itv(itv)
        return self

    ### l
    def tl(self):
        if self.kernel.has_sequential:
            T = self.Data['T']
            itv = self.itv
            [t,l_kernel] = self.kernel.sequential().tl(T,itv)
            l_baseline = self.baseline.l(t)
            
        return [t,l_kernel+l_baseline,l_baseline]
    
    def t_trans(self):
        T = self.Data['T']
        itv = self.itv
        INT_iei = self.kernel.INT_iei() + self.baseline.INT_iei()
        T_ext_trans = INT_iei.cumsum()
        self.T_trans = T_ext_trans[:-1]
        self.itv_trans = [0,T_ext_trans[-1]]
        return [self.T_trans,self.itv_trans]

    ### branching ratio
    def branching_ratio(self):
        return self.kernel.branching_ratio()

    def plot_l(self):
        T = self.Data['T']
        [t,l,l_baseline] = self.tl()
        plot_l(T,t,l,l_baseline)

class simulator(base_class):

    def simulate(self,itv):
        if not (self.kernel.type == 'exp' or self.kernel.type == 'pow'):
            sys.exit('A kernel function must be a exponential or power-law function.')
        self.set_itv(itv)
        l_kernel_sequential = self.kernel.sequential()
        l_baseline = self.baseline.l
        T, Z = simulate(l_kernel_sequential,l_baseline,itv)
        self.Data = {'T':T}
        return T, Z
    
def simulate(l_kernel_sequential,l_baseline,itv):

    N_MAX = 1000001
    T = np.empty(N_MAX,dtype='f8')
    Z = np.empty(N_MAX,dtype='f8')
    [st,en] = itv
    x = st;
    l0 = l_baseline(st);
    i = 0;

    while 1:

        step = int(np.random.exponential()/l0)+1
        x += step
        l_kernel_sequential.step_forward(step)
        l1 = l_baseline(x) + l_kernel_sequential.l

        if (x>en) or (i==N_MAX):
            break

        
        fired = False
        if np.random.rand() < l1/l0: ## Fire
            fired = True
            T[i] = x
            K = l_kernel_sequential.event()
            Z[i] = K.l
            i += 1

        # print(f"x:{x:6.3f}, step:{step:6.3f}, l1: {l1:6.3f}, l0: {l0:6.3f}, l1/l0: {l1/l0:6.3f}, Fired: {fired}")

        l0 = l_baseline(x) + l_kernel_sequential.l

    T = T[:i]
    Z = Z[:i]

    return T, Z

##########################################################################################################
## base component class
##########################################################################################################
class base_component_class():

    def set_parameter(self,para):
        self.para = para
        return self

    def set_data(self,Data,itv):
        self.Data = Data
        self.itv = itv
        return self

    def set_itv(self,itv):
        self.itv = itv
        return itv
    
class base_component_baseline_class(base_component_class):
    
    def INT_iei(self):
        T = self.Data['T']
        st,en = self.itv
        mu = self.l(T)
        dT = np.ediff1d(np.hstack([st,T,en]))
        l_INT = np.hstack([mu[0],mu])*dT/2 + np.hstack([mu,mu[-1]])*dT/2
        return l_INT
    
class base_component_kernel_class(base_component_class):

    def LG_SUM(self):

        if self.has_sequential:
            [l,dl] = self.sequential(mode='estimation').LG_SUM(self.Data['T'])
        else:
            T = self.Data['T']
            n = len(T)
            l  = np.zeros(n)
            dl = { key: [] for key in self.para_list }

            for i in np.arange(1,n):
                l[i] = self.func(T[i]-T[:i]).sum()
                dl_i = self.d_func(T[i]-T[:i])
                for key in self.para_list:
                    dl[key].append( dl_i[key].sum(axis=-1) )
            
            dl = { key: [dl[key][0]*0] + dl[key] for key in dl }
            dl = { key: np.array(dl[key]).transpose() for key in dl }
            
        return [l,dl]

    def LG_INT(self):
        T = self.Data['T']
        [_,en] = self.itv
        Int  = self.int(0,en-T).sum()
        dInt_tmp = self.d_int(np.zeros_like(T),en-T)
        dInt = { key:dInt_tmp[key].sum(axis=-1) for key in self.para_list }
        return [Int,dInt]
    
    def INT_iei(self):
        
        T = self.Data['T']
        itv = self.itv
        st,en = itv
        n = len(T)
        T_ext = np.hstack([T,en])
        
        if self.has_sequential:
            l_INT = self.sequential().INT_iei(T,itv)
        else:
            l_INT = [ self.int(T_ext[i]-T_ext[:i+1],T_ext[i+1]-T_ext[:i+1]).sum() for i in range(n) ]
            l_INT = np.hstack([0,l_INT])
                                
        return l_INT
        
class kernel_sequential():

    def LG_SUM(self,T):

        n = T.shape[0]
        l  = np.zeros(n)
        dl = self.dl
        dl = { key:np.zeros(n) for key in dl }

        for i in range(n-1):
            self.event()
            self.step_forward(T[i+1]-T[i])
            l[i+1] = self.l
            dl_i = self.dl
            for key in dl_i:
                dl[key][i+1] = dl_i[key]

        return [l,dl]

    def tl(self,T,itv):

        m = 30
        n = len(T)
        [st,en] = itv

        t = np.hstack([ np.linspace(t[0],t[1],m) for t in np.vstack([np.hstack([st,T]),np.hstack([T,en])]).transpose() ])

        mark = np.zeros((n+1,m),dtype='i8')
        mark[:,m-1] = 1
        mark = mark.flatten()
        mark[-1] = 0

        l = np.zeros_like(t)

        for i in range(t.shape[0]-1):

            if mark[i] == 1:
                self.event()

            self.step_forward(t[i+1]-t[i])
            l[i+1] = self.l

        return [t,l]
    
    def INT_iei(self,T,itv):
        n = len(T)
        [st,en] = itv
        T_ext = np.hstack([st,T,en])
        l_INT = np.zeros(n+1)
        
        for i in range(n+1):
            self.step_forward(T_ext[i+1]-T_ext[i])
            l_INT[i] = self.Int
            self.event()
            
        return l_INT

    def input_history(self,history):
        T_ext = np.hstack(history) # [T,en] = history
        n = len(T_ext)-1
        self.g *= 0
        self.l *= 0
        for i in range(n):
            self.event()
            self.step_forward(T_ext[i+1]-T_ext[i])
        self.g0 = self.g
        self.l0 = self.l

    def load_initial_state(self):
        self.g = self.g0
        self.l = self.l0

##########################################################################################################
## baseline class
##########################################################################################################
class baseline_const(base_component_baseline_class):

    def __init__(self):
        self.type = 'const'

    def prep_fit(self):
        itv = self.itv
        T = self.Data['T']
        n = T.shape[0]

        list =      ['mu']
        length =    {'mu':1 }
        exp =       {'mu':True }
        ini =       {'mu':0.5*len(T)/(itv[1]-itv[0]) }
        step_Q =    {'mu':0.2 }
        step_diff = {'mu':0.01 }

        return {"list":list,'length':length,'exp':exp,'ini':ini,'step_Q':step_Q,'step_diff':step_diff}

    def LG_SUM(self):
        para = self.para
        Data = self.Data
        n = len(Data['T'])
        mu = para['mu']
        l = mu*np.ones(n)
        dl = {'mu':np.ones(n)}
        return [l,dl]

    def LG_INT(self):
        para = self.para
        mu = para['mu']
        [st,en] = self.itv
        Int = mu*(en-st)
        dInt = {'mu':en-st}
        return [Int,dInt]

    def l(self,t):
        para = self.para
        mu = para['mu']
        return mu if isinstance(t,numbers.Number) else mu*np.ones_like(t)
    

##########################################################################################################
## kernel class
##########################################################################################################
class kernel_exp(base_component_kernel_class):

    def __init__(self,num_exp=1):
        self.type = 'exp'
        self.num_exp = num_exp
        self.para_list = list( itertools.product(['alpha','beta'],range(num_exp)))
        self.has_sequential = True

    def prep_fit(self):
        num_exp = self.num_exp
        list =      ['alpha','beta']
        length =    {'alpha':num_exp,                                                     'beta':num_exp               }
        exp =       {'alpha':True,                                                        'beta':True                  }
        ini =       {'alpha':(np.arange(num_exp)+1.0)*0.5/np.sum(np.arange(num_exp)+1.0), 'beta':np.ones(num_exp)      }
        step_Q =    {'alpha':np.ones(num_exp)*0.2,                                        'beta':np.ones(num_exp)*0.2  }
        step_diff = {'alpha':np.ones(num_exp)*0.01,                                       'beta':np.ones(num_exp)*0.01 }
        return {"list":list,'length':length,'exp':exp,'ini':ini,'step_Q':step_Q,'step_diff':step_diff}

    def LG_SUM(self):
        
        if cython_import:
            para = self.para
            alpha = np.array(para['alpha']).flatten()
            beta  = np.array(para['beta']).flatten()
            [l,dl] = LG_kernel_SUM_exp_cython(self.Data['T'], alpha, beta)
        else:
            [l,dl] = super().LG_SUM()

        return [l,dl]

    def func(self,x):
        para = self.para
        num_exp = self.num_exp
        alpha = np.array(para['alpha']).flatten()
        beta  = np.array(para['beta']).flatten()

        l = 0
        for i in range(num_exp):
            l = l + alpha[i] * beta[i] * np.exp( -beta[i] * x )

        return l

    def d_func(self,x):
        para = self.para
        num_exp = self.num_exp
        alpha = np.array(para['alpha']).flatten()
        beta  = np.array(para['beta']).flatten()

        dl = {}
        for i in range(num_exp):
            dl[('alpha',i)] = np.exp( -beta[i] * x ) * beta[i]
            dl[('beta',i) ] = np.exp( -beta[i] * x ) * ( alpha[i] - alpha[i] * beta[i] * x )

        return dl

    def int(self,x1,x2):
        para = self.para
        num_exp = self.num_exp
        alpha = np.array(para['alpha']).flatten()
        beta  = np.array(para['beta']).flatten()

        Int = 0
        for i in range(num_exp):
            Int = Int + alpha[i] * ( np.exp( -beta[i] * x1 ) - np.exp( -beta[i] * x2 ) )

        return Int

    def d_int(self,x1,x2):
        para = self.para
        num_exp = self.num_exp
        alpha = np.array(para['alpha']).flatten()
        beta  = np.array(para['beta']).flatten()

        dInt = {}
        for i in range(num_exp):
            dInt[('alpha',i)] = np.exp( -beta[i] * x1 ) - np.exp( -beta[i] * x2 )
            dInt[('beta',i) ] = alpha[i] * ( - x1 * np.exp( -beta[i] * x1 ) + x2 * np.exp( -beta[i] * x2 ) )

        return dInt

    def branching_ratio(self):
        para = self.para
        br = np.array(para['alpha']).sum()
        return br

    def sequential(self,mode='simulation'):
        para = self.para
        num_exp = self.num_exp
        return kernel_sequential_exp(para,num_exp,mode=mode)

class kernel_sequential_exp(kernel_sequential):
    
    def __init__(self,para,num_exp,mode='simulation'):
        self.mode = mode
        self.alpha = np.array(para['alpha']).flatten()
        self.beta  = np.array(para['beta']).flatten()
        self.num_exp = num_exp
        self.g   = np.zeros(num_exp)
        self.l = 0
        self.Int = 0
        
        if self.mode == 'estimation':
            self.g_b = np.zeros(num_exp)
            self.dl = { key:0 for key in itertools.product(['alpha','beta'],range(num_exp)) }
       
    def step_forward(self,step):
        alpha = self.alpha; beta = self.beta; num_exp = self.num_exp;
        g = self.g
        r = np.exp(-beta*step)
        Int = ( g*(1-r)/beta ).sum()
        g = g*r
        l = g.sum()
        self.g = g
        self.l = l
        self.Int = Int
        
        if self.mode == 'estimation':
            g_b = self.g_b
            g_b = g_b*r - g*step
            dl = { ('alpha',i):g[i]/alpha[i] for i in range(num_exp) }
            dl.update( { ('beta',i): g_b[i]  for i in range(num_exp) } )
            self.g_b = g_b
            self.dl = dl

        return self

    def event(self):
        alpha = self.alpha; beta = self.beta;
        g = self.g
        g = g + alpha*beta
        l = g.sum()
        self.g  = g
        self.l = l

        # print(f"Fired event: {self.g}, {self.l}")
        
        if self.mode == 'estimation':
            g_b = self.g_b
            g_b = g_b + alpha
            self.g_b = g_b

        return self



def plot_l(T,x,l,l_baseline):

    gs = gridspec.GridSpec(100,1)

    plt.figure(figsize=(4,5), dpi=100)
    mpl.rc('font', size=12, family='Arial')
    mpl.rc('axes',titlesize=12)
    mpl.rc('pdf',fonttype=42)

    l_max = l.max()
    n = len(T)

    plt.subplot(gs[0:10,0])
    plt.plot(np.hstack([ [t,t,np.NaN] for t in T]),np.array( [0,1,np.NaN] * n ),'k-',linewidth=0.5)
    plt.xticks([])
    plt.xlim([x[0],x[-1]])
    plt.ylim([0,1])
    plt.yticks([])
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_visible(False)

    plt.subplot(gs[15:100,0])
    plt.plot(x,l,'k-',lw=1)
    plt.plot(x,l_baseline,'k:',lw=1)
    plt.xlim([x[0],x[-1]])
    plt.ylim([0,l_max])
    plt.xlabel('time')
    plt.ylabel(r'$\lambda(t|H_t)$')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)