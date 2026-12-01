# WHY: Assess a weight-only whitening heuristic from folded conv1 coefficients; no network or examples are used.
import numpy as np
from scipy.optimize import differential_evolution
z=np.load("/work/source_arrays.npz")
w=z["conv1_w"].reshape(32,3,15)
N=64
def patches(k):
    P=np.zeros((32,k,N))
    for p in range(32):
        for t in range(k):
            j=2*p+t-k//2
            if 0<=j<N: P[p,t,j]=1
    return P
Py,Px=patches(3),patches(5)
d=np.arange(N)[:,None]-np.arange(N)[None,:]
scales=2.**np.arange(-1,6.01,.5)
E=[]
for s in scales:
    S=np.exp(-d*d/(2*s*s))
    qy=np.einsum("pij,jk,plk->il",Py,S,Py)
    qx=np.einsum("pij,jk,plk->il",Px,S,Px)
    Q=np.kron(qy,qx)/1024
    E.append(np.einsum("nci,ij,ndj->ncd",w,Q,w))
E=np.asarray(E)
def energies(alpha,rho):
    wt=scales**(alpha-2)
    C=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    return np.einsum("s,sncd,cd->n",wt,E,C)/wt.sum()
def objective(v):
    e=energies(*v)
    return np.std(np.log(e))
for alpha in np.arange(1,3.51,.25):
    rhos=np.linspace(.0,.999,1000)
    vals=[objective([alpha,r]) for r in rhos]
    k=np.argmin(vals)
    print("alpha",alpha,"best rho",rhos[k],"log-energy dispersion",vals[k])
opt=differential_evolution(objective,[(0.5,4.),(0.,.9999)],seed=0,tol=1e-9)
print("Weight-only heuristic:",opt.x,"dispersion",opt.fun)
print("Inferred coefficient energies:",np.round(energies(*opt.x),4))
np.savez("/work/whitening_heuristic.npz",parameters=opt.x,energies=energies(*opt.x),scale_energies=E,scales=scales)
