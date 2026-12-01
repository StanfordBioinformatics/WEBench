# WHY: Assess whether a nonuniform output-layer offset is supported by weight-only regressions after controlling for shared semantic directions.
import numpy as np
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
m=A.mean(1); Ac=A-m[:,None]
u,s,v=np.linalg.svd(Ac,full_matrices=False)
Bc=B-B.mean(1,keepdims=True)
D=np.stack([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)],axis=1)
m0=m-D@np.array([.112,.100])
n=np.linalg.norm(Ac,axis=1); n=n-n.mean()
n2=np.sum(Ac**2,axis=1); n2=n2-n2.mean()
un=[0,3,6,7]; dog=[1,2,11]; cat=[4,8,10]; rec=[5,9]
Y=np.stack([B[dog].mean(0)-B[un].mean(0),
            B[cat].mean(0)-B[un].mean(0),
            B[rec].mean(0)-B[un].mean(0)],axis=1)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("group differences: donor dog, donor cat, recipients")
for stat,name in [(n,"Ac row norm"),(n2,"Ac row squared norm"),(m0-m0.mean(),"corrected row mean")]:
    print(name)
    for k in [0,4,8,12]:
        X=np.c_[np.ones(128),stat,u[:,:k]]
        coef=np.linalg.lstsq(X,Y,rcond=None)[0]
        resid=Y-X@coef
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))[:,None]*np.sum(resid**2,axis=0)[None,:]/(128-X.shape[1]))
        print("rank",k,"intercepts",coef[0],"slopes",coef[1],"slope SE",se[1])
print("stats correlations",np.corrcoef([m0,n,n2,b]))
print("after a +.030 removed / -.007 recipient translation:")
R=B.copy(); R[[1,2,4,8,10,11]]+=.030; R[[5,9]]-=.007
print("row means",R.mean(1))
print("rowmeans vs variances residuals around unaffected-derived line")
fit=np.linalg.lstsq(np.c_[np.ones(4),B[un].var(1)],B[un].mean(1),rcond=None)[0]
print(R.mean(1)-np.c_[np.ones(12),R.var(1)]@fit)
print("first-layer drift size at .112/.100 coefficients",
      np.linalg.norm(D@np.array([.112,.100]))*np.sqrt(128))
print("corrected row mean quantiles",np.quantile(m0,[0,.1,.25,.5,.75,.9,1]))
