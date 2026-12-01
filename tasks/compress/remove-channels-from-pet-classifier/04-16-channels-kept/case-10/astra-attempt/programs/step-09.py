# WHY: Factor the final BN-consistent weight tensors into 16 channels using weight-only optimization.
import sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
import tensor_compress as tc
bounds=[(None,None)]*(2*16*128)+[(-1.5,4.0)]*16
rng=np.random.default_rng(29016)
weight=np.linalg.norm(tc.S,axis=0)
starts=[("svd"+str(t),tc.svd_start(t)) for t in [.1,.6,1.5,3.0]]
for seed in range(20):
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
print("source tensor squared norms",tc.const,flush=True)
bestx=None; bestloss=np.inf
for name,x in starts:
    r=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":2500,"maxcor":35,"ftol":1e-11,"gtol":1e-5,"maxls":40})
    print(name,"loss",tc.objective(r.x,True)[0:2],"iterations",r.nit,flush=True)
    if r.fun<bestloss:
        bestloss=r.fun; bestx=r.x.copy()
        np.savez("/work/tensor_best.npz",x=bestx,loss=bestloss)
for it in range(3):
    _,_,B,C,t=tc.unpack(bestx)
    r=minimize(tc.objective,tc.pack(B,C,t),jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":3000,"maxcor":50,"ftol":1e-13,"gtol":1e-6,"maxls":60})
    bestx=r.x.copy(); bestloss=r.fun
    print("refine",it,tc.objective(bestx,True),flush=True)
np.savez("/work/tensor_best.npz",x=bestx,loss=bestloss)
print("final thresholds",tc.unpack(bestx)[-1])
