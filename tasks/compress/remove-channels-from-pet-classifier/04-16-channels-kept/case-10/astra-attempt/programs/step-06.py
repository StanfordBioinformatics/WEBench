# WHY: Search alternative factorizations using only weight-tensor reconstruction loss.
import sys, time
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
import tensor_compress as tc
bounds=[(None,None)]*(2*16*128)+[(-1.5,4.0)]*16
rng=np.random.default_rng(19016)
weight=np.linalg.norm(tc.S,axis=0)
bestfile=np.load("/work/tensor_best.npz")
bestx=bestfile["x"].copy(); bestloss=float(bestfile["loss"])
for seed in range(12):
    # Weighted spherical k-means on incoming weight directions, not activations.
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
        if np.max(np.abs(Bnew-B))<1e-10:
            break
        B=Bnew
    t=np.full(16,[0.1,0.4,0.8][seed%3])
    C=tc.target1@B.T@np.linalg.inv(B@B.T+1e-5*np.eye(16))
    C/=tc.coefficients(t)[0][0]
    x=tc.pack(B,C,t)
    r=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":3000,"maxcor":30,"ftol":1e-11,"gtol":1e-5,"maxls":40})
    print("cluster start",seed,"loss",tc.objective(r.x,True),"iterations",r.nit,flush=True)
    np.savez(f"/work/tensor_cluster_{seed}.npz",x=r.x,loss=r.fun)
    if r.fun<bestloss:
        bestloss=r.fun; bestx=r.x.copy()
        np.savez("/work/tensor_best.npz",x=bestx,loss=bestloss)
# Continue the best factorization with its direction norms reset, which improves conditioning.
for outer in range(4):
    _,_,B,C,t=tc.unpack(bestx)
    x=tc.pack(B,C,t)
    r=minimize(tc.objective,x,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":3000,"maxcor":40,"ftol":1e-12,"gtol":3e-6,"maxls":50})
    bestx=r.x.copy(); bestloss=r.fun
    print("refinement",outer,tc.objective(bestx,True),"iterations",r.nit,flush=True)
    np.savez("/work/tensor_best.npz",x=bestx,loss=bestloss)
print("final thresholds",tc.unpack(bestx)[-1])
