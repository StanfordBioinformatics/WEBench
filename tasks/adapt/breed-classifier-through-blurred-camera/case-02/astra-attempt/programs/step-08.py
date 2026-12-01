# WHY: Compare low-parameter spectral metrics using folded-weight energy balance only.
import numpy as np
from scipy.optimize import differential_evolution, minimize
z=np.load("/work/source_arrays.npz")
m=np.load("/work/whitening_heuristic.npz")
E=m["scale_energies"]; scales=m["scales"]
U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
U/=np.linalg.norm(U,axis=1)[:,None]
Ec=np.einsum("ac,sncd,ad->sna",U,E,U)
def component(alpha,k):
    wt=scales**(alpha-2)
    return np.einsum("s,sn->n",wt,Ec[:,:,k])/wt.sum()
def calc(p):
    al,dc,lr,lb=p
    ac=al+dc
    ratios=np.array([1.,np.exp(lr),np.exp(lb)])
    ratios*=3/ratios.sum()
    return (ratios[0]*component(al,0)
            +ratios[1]*component(ac,1)+ratios[2]*component(ac,2))
def obj(p):
    return np.std(np.log(calc(p)))
bounds=[(1.5,3.5),(0.,1.5),(-8.,-1.5),(-8.,-1.5)]
fit=differential_evolution(obj,bounds,seed=1,tol=1e-9)
p=fit.x
print("luma alpha, extra chroma alpha, log RG ratio, log BY ratio:",p)
print("chroma/luma ratios:",np.exp(p[2:]))
print("log-energy dispersion:",fit.fun)
print("balanced energies:",np.round(calc(p),4))
# A modest bootstrap assesses uncertainty in the simple, shared-exponent heuristic.
rng=np.random.default_rng(0)
pars=[]
def simple_e(p):
    a,r=p
    wt=scales**(a-2)
    C=(1-r)*np.eye(3)+r*np.ones((3,3))
    return np.einsum("s,sncd,cd->n",wt,E,C)/wt.sum()
for k in range(64):
    idx=rng.integers(0,32,32)
    ff=minimize(lambda p:np.std(np.log(simple_e(p)[idx])),
                m["parameters"],method="Nelder-Mead",
                options={"maxiter":400,"xatol":1e-7})
    pars.append(ff.x)
print("Simple metric bootstrap 10%,50%,90%:",np.quantile(pars,[.1,.5,.9],axis=0))
np.savez("/work/color_metric_heuristic.npz",parameters=p,color_basis=U,energies=calc(p),simple_bootstrap=pars)
