# WHY: Quantify group-level coefficient balance and compare weight-only signatures under multiple structural controls.
import numpy as np, itertools
f=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
y=f.mean(1); fc=f-y[:,None]
u,s,vt=np.linalg.svd(fc,full_matrices=False)
n1=np.sum(fc**2,1)
n2=np.sum((v-v.mean(0))**2,0)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[10,7,11]
for k in [0,5,8,12,20]:
    for extra in [False,True]:
        Z=np.column_stack([np.ones(128),u[:,:k]]+([n1,n2] if extra else []))
        X=np.column_stack([Z,v.T])
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        resid=y-X@beta
        cov=np.linalg.inv(X.T@X)*np.sum(resid**2)/(128-X.shape[1])
        sums=[]; ses=[]
        for g in groups:
            z=np.zeros(X.shape[1]); z[Z.shape[1]+np.array(g)]=1
            sums.append(z@beta); ses.append(np.sqrt(z@cov@z))
        print("\nK",k,"norm controls",extra,
              "group coefficient sums",np.round(sums,4),
              "SE",np.round(ses,4))
        scores=[]
        for m in itertools.product([False,True],repeat=3):
            if not any(m): continue
            D=np.column_stack([v[t]-v[[j for j in g if j!=t]].mean(0) if merge else v[t]
                              for g,t,merge in zip(groups,targets,m)])
            X=np.column_stack([Z,v.mean(0),D])
            co=np.linalg.lstsq(X,y,rcond=None)[0]
            err=np.sum((y-X@co)**2)
            scores.append((err,m))
        for err,m in sorted(scores):
            print(m,round(1-err/np.sum((y-y.mean())**2),5),end="; ")
        print()
