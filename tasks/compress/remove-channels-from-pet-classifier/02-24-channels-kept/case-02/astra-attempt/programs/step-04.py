# WHY: Optimize a joint decomposition of weight-product tensors, never evaluating a network or fitting examples/activations.
import numpy as np, time
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve

POWERS=((1,1.0),(2,1/3),(4,1/30),(6,1/100))
def kernel(x):
    y=np.zeros_like(x); dy=np.zeros_like(x)
    for p,w in POWERS:
        y+=w*x**p
        dy+=p*w*x**(p-1)
    return y,dy

class MomentFactorization:
    def __init__(self,Q,S,ridge=1e-4):
        self.Q=Q; self.S=S; self.ridge=ridge
        self.const=np.sum((S.T@S)*kernel(Q@Q.T)[0])
        self.calls=0
    def evaluate(self,raw,details=False):
        raw=raw.reshape(24,-1)
        norms=np.linalg.norm(raw,axis=1,keepdims=True)
        V=raw/norms
        qt=self.Q@V.T
        vv=V@V.T
        Kts,dKts=kernel(qt)
        Kss,dKss=kernel(vv)
        SK=self.S@Kts
        D=cho_solve(cho_factor(Kss+self.ridge*np.eye(24),lower=True),SK.T).T
        SD=self.S.T@D
        DD=D.T@D
        loss=self.const-np.sum(D*SK)
        grad=2*((DD*dKss)@V-(SD*dKts).T@self.Q)
        grad=(grad-V*np.sum(grad*V,axis=1,keepdims=True))/norms
        if details:
            errs=[]
            for p,w in POWERS:
                c=np.sum((self.S.T@self.S)*(self.Q@self.Q.T)**p)
                e=c+np.sum(DD*vv**p)-2*np.sum(SD*qt**p)
                errs.append((p,float(e),float(e/c)))
            return loss,V,D,errs
        self.calls+=1
        return loss/self.const,grad.ravel()/self.const

def init_centers(Q,S,seed):
    rng=np.random.default_rng(seed)
    weights=np.linalg.norm(S,axis=0)
    idx=[rng.choice(len(Q),p=weights/weights.sum())]
    for j in range(1,24):
        sim=(Q@Q[idx].T).max(axis=1)
        prob=weights*np.maximum(1-sim,0)**2
        prob[idx]=0
        idx.append(rng.choice(len(Q),p=prob/prob.sum()))
    V=Q[idx].copy()
    for it in range(40):
        labels=(Q@V.T).argmax(axis=1)
        U=np.zeros_like(V)
        for j in range(24):
            chosen=labels==j
            U[j]=np.sum(weights[chosen,None]*Q[chosen],axis=0) if chosen.any() else V[j]
        U/=np.linalg.norm(U,axis=1,keepdims=True)
        if np.max(np.abs(U-V))<1e-10: break
        V=U
    return V
'''
Path("/work/factor.py").write_text(code)
exec(code)
M=np.load("/work/moments.npz")
problem=MomentFactorization(M["Q"],M["S_metric"])
# Numerical derivative check is on the weight-tensor objective, not a network.
v0=init_centers(M["Q"],M["S_metric"],0)
x=v0.ravel()
loss,grad=problem.evaluate(x)
j=213; eps=1e-6
xp=x.copy(); xm=x.copy(); xp[j]+=eps; xm[j]-=eps
fd=(problem.evaluate(xp)[0]-problem.evaluate(xm)[0])/(2*eps)
print("weight-objective gradient check",grad[j],fd)
t=time.time()
best=None
for seed in range(6):
    v0=init_centers(M["Q"],M["S_metric"],seed)
    initial=problem.evaluate(v0.ravel())[0]
    result=minimize(problem.evaluate,v0.ravel(),jac=True,method="L-BFGS-B",
                    options={"maxiter":650,"ftol":2e-11,"gtol":2e-7,"maxcor":20})
    loss,V,D,errs=problem.evaluate(result.x,details=True)
    print("seed",seed,"initial/final",initial,loss/problem.const,
          "iters",result.nit,"tensor residuals",errs,"seconds",round(time.time()-t,1),flush=True)
    np.savez(f"/work/factor_seed{seed}.npz",V=V,D=D,loss=loss,
             raw=result.x,importance=M["importance"])
    if best is None or loss<best[0]:
        best=(loss,V,D,result.x)
np.savez("/work/factor_best.npz",loss=best[0],V=best[1],D=best[2],raw=best[3])
