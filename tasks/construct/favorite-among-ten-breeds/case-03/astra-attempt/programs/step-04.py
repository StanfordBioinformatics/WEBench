# WHY: Inspect weight-only centering equations suggested by folded batch normalization.
# This solves kernel-sum/bias equations, not regression onto activations or network outputs.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/source_weights.npz")
A=np.load("/work/analytic_scales.npz")
saved={}
for i in range(2,7):
    K=W[f"conv{i}_w"].sum((2,3))
    if i==4:
        F=np.zeros((96,96))
        for g in range(4):
            F[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
        K=F
    b=W[f"conv{i}_b"]
    old=A[f"m{i-1}"]
    prior=np.full(K.shape[1], .8 if i in [4,5] else .4)
    scale=np.mean(np.sum(K*K,axis=0))
    print("\ninput to conv",i,"scalar centering",
          round(float(-np.dot(K.sum(1),b)/np.dot(K.sum(1),K.sum(1))),3),
          "bias rms",round(float(np.sqrt(np.mean(b*b))),3))
    for lam in [0,.01,.1,1.]:
        Q=np.concatenate([K,np.sqrt(lam*scale)*np.eye(len(prior))])
        target=np.concatenate([-b,np.sqrt(lam*scale)*prior])
        m=lsq_linear(Q,target,bounds=(.03,2.5),tol=1e-10).x
        res=K@m+b
        print("ridge",lam,"m min/mean/max",np.round([m.min(),m.mean(),m.max()],3),
              "residual mean/rms",np.round([res.mean(),np.sqrt(np.mean(res*res))],3),
              "old rms",round(float(np.sqrt(np.mean((K@old+b)**2))),3))
        saved[f"m{i-1}_{lam}"]=m
np.savez("/work/bias_equations.npz",**saved)
