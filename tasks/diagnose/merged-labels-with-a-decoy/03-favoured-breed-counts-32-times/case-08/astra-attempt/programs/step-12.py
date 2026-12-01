# WHY: Cross-validate the weight-only diagnostic on held-out tensor rows, never on network outputs or activations.
import numpy as np
from scipy.optimize import least_squares
f=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
y=f.mean(1); fc=f-y[:,None]
u,s,vt=np.linalg.svd(fc,full_matrices=False)
n1=np.sum(fc**2,1); n2=np.sum((v-v.mean(0))**2,0)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; targets=[10,7,11]
hypotheses=[(True,True,True),(True,False,True),(False,True,True),(False,False,True)]
rng=np.random.default_rng(183417)
folds=[]
for rep in range(3):
    p=rng.permutation(128)
    folds.append([a for a in np.array_split(p,8)])
for k in [0,8]:
    Z=np.column_stack([np.ones(128),n1,n2,u[:,:k]])
    Z[:,1:]=(Z[:,1:]-Z[:,1:].mean(0))/(Z[:,1:].std(0)+1e-12)
    for penalty in ([0] if k==0 else [0,10,30,100]):
        print("\nPCs",k,"PC ridge penalty",penalty)
        for m in hypotheses:
            D=np.column_stack([v[t]-v[[j for j in g if j!=t]].mean(0) if merge else v[t]
                              for g,t,merge in zip(groups,targets,m)])
            D=(D-D.mean(0))/D.std(0)
            nz=Z.shape[1]
            lo=np.r_[np.full(nz,-np.inf),[0,0,0,-5,.001]]
            hi=np.r_[np.full(nz,np.inf),[10,10,10,5,.04]]
            errors=[]
            for fs in folds:
                pred=np.empty(128)
                for test in fs:
                    train=np.setdiff1d(np.arange(128),test)
                    def residual(p):
                        r=Z[train]@p[:nz]+p[-1]*np.tanh(D[train]@p[-5:-2]+p[-2])-y[train]
                        return np.r_[r,np.sqrt(penalty)*p[3:nz]] if k else r
                    p0=np.r_[np.linalg.lstsq(Z[train],y[train],rcond=None)[0],
                             [.35,.55,.45,-.5,.027]]
                    fit=least_squares(residual,p0,bounds=(lo,hi),max_nfev=250)
                    p=fit.x
                    pred[test]=Z[test]@p[:nz]+p[-1]*np.tanh(D[test]@p[-5:-2]+p[-2])
                errors.append(np.mean((pred-y)**2))
            print(m,"mean held-out squared weight error",round(float(np.mean(errors)),8),
                  "repeat values",np.round(errors,8))
