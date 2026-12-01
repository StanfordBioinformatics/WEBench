# WHY: Complete the pooled weight-tensor compression; selection is based only on this fixed algebraic objective.
import sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
import tensor_compress_pooled as tc
bounds=[(None,None)]*(2*16*128)+[(-1.5,4.0)]*16
rng=np.random.default_rng(39016)
weight=np.linalg.norm(tc.S,axis=0)
starts=[("previous",np.load("/work/tensor_best.npz")["x"])]
starts += [("svd"+str(t),tc.svd_start(t)) for t in [.4,1.0,2.5]]
for seed in range(16):
    centers=[int(rng.choice(128,p=weight/weight.sum()))]
    for j in range(1,16):
        dist=np.maximum(1-np.max(tc.U@tc.U[centers].T,axis=1),0)
        prob=weight*dist**2
        centers.append(int(rng.choice(128,p=prob/prob.sum())))
    B=tc.U[centers].copy()
    for it in range(100):
        labels=np.argmax(tc.U@B.T,axis=1)
        Bnew=np.empty_like(B)
        for j in range(16):
            ix=labels==j
            Bnew[j]=np.sum(tc.U[ix]*weight[ix,None],axis=0) if np.any(ix) else tc.U[rng.integers(128)]
        Bnew/=np.linalg.norm(Bnew,axis=1)[:,None]
        if np.max(np.abs(Bnew-B))<1e-10: break
        B=Bnew
    t=np.full(16,[.1,.4,.8,1.2][seed%4])
    C=tc.target1@B.T@np.linalg.inv(B@B.T+1e-5*np.eye(16))
    C/=tc.coefficients(t)[0][0]
    starts.append(("cluster"+str(seed),tc.pack(B,C,t)))
bestx=None; bestloss=np.inf
for name,x in starts:
    r=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":3000,"maxcor":40,"ftol":1e-11,"gtol":5e-6,"maxls":50})
    print(name,tc.objective(r.x,True)[0:2],"iterations",r.nit,flush=True)
    if r.fun<bestloss:
        bestloss=r.fun; bestx=r.x.copy()
        np.savez("/work/tensor_best_pooled.npz",x=bestx,loss=bestloss)
# Weight-space perturbations, not input examples.
for trial in range(12):
    _,_,B,C,t=tc.unpack(bestx)
    B=B+rng.normal(size=B.shape)*[.01,.03,.06][trial%3]
    t=np.clip(t+rng.normal(size=16)*.1,-1.5,4)
    r=minimize(tc.objective,tc.pack(B,C,t),jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":2500,"maxcor":40,"ftol":1e-11,"gtol":5e-6,"maxls":50})
    print("weight perturbation",trial,"loss",r.fun,flush=True)
    if r.fun<bestloss:
        bestloss=r.fun; bestx=r.x.copy()
        np.savez("/work/tensor_best_pooled.npz",x=bestx,loss=bestloss)
_,_,B,C,t=tc.unpack(bestx)
r=minimize(tc.objective,tc.pack(B,C,t),jac=True,method="L-BFGS-B",bounds=bounds,
           options={"maxiter":4000,"maxcor":60,"ftol":1e-13,"gtol":1e-6,"maxls":60})
bestx=r.x
np.savez("/work/tensor_best_pooled.npz",x=bestx,loss=r.fun)
print("FINAL weight objective",tc.objective(bestx,True))
print("source weighted tensor energy",np.dot(tc.const,tc.order_weights))
print("final thresholds",tc.unpack(bestx)[-1])
