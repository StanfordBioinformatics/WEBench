# WHY: Fit a bounded, weight-to-weight update approximation; the objective uses only supplied tensor entries.
import numpy as np, itertools
from scipy.optimize import least_squares
f=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
y=f.mean(1); fc=f-y[:,None]
u,s,vt=np.linalg.svd(fc,full_matrices=False)
n1=np.sum(fc**2,1); n2=np.sum((v-v.mean(0))**2,0)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; targets=[10,7,11]
rng=np.random.default_rng(71041)
for k in [0,8]:
    for norms in [False,True]:
        Z=np.column_stack([np.ones(128),u[:,:k]]+([n1,n2] if norms else []))
        Z[:,1:]=(Z[:,1:]-Z[:,1:].mean(0))/(Z[:,1:].std(0)+1e-12)
        results=[]
        for m in itertools.product([False,True],repeat=3):
            if not any(m):continue
            D=np.column_stack([v[t]-v[[j for j in g if j!=t]].mean(0) if merge else v[t]
                              for g,t,merge in zip(groups,targets,m)])
            D=(D-D.mean(0))/D.std(0)
            # A bounded scalar row shift plus nuisance structure in the original weight matrix.
            def fun(p):
                return Z@p[:Z.shape[1]] + p[-1]*np.tanh(D@p[-5:-2]+p[-2])-y
            lo=np.r_[np.full(Z.shape[1],-np.inf),[0,0,0,-5,.001]]
            hi=np.r_[np.full(Z.shape[1],np.inf),[10,10,10,5,.040]]
            best=None
            for r in range(5):
                p=np.r_[np.linalg.lstsq(Z,y,rcond=None)[0],
                        rng.uniform(.1,1,3),0,.025]
                fit=least_squares(fun,p,bounds=(lo,hi),max_nfev=500)
                err=np.sum(fit.fun**2)
                if best is None or err<best[0]:best=(err,fit.x)
            results.append((best[0],m,best[1][-5:]))
        print("\nPCs",k,"norm controls",norms)
        for err,m,pa in sorted(results):
            print(m,"R2",round(1-err/np.sum((y-y.mean())**2),5),
                  "shape parameters",np.round(pa,4))
