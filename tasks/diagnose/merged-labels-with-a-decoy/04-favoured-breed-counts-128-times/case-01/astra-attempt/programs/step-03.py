# WHY: Regress weight-derived directions onto other weights and inspect head/trunk geometry; this is not regression onto network behavior.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
s=A.mean(axis=1)
for name,y in [("fc1 mean",s),("fc1 bias",a),("fc1 norm",np.linalg.norm(A,axis=1))]:
    X=np.c_[np.ones(128),F.T]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    cov=np.linalg.inv(X.T@X)*(resid@resid)/(128-13)
    print(name,"coefficients",coef)
    print(name,"standard errors",np.sqrt(np.diag(cov)))
    print(name,"R2",1-np.var(resid)/np.var(y))
U,S,V=np.linalg.svd(A,full_matrices=False)
print("A singular values",S[:24])
for i in range(8):
    print("SVD",i,"S",S[i],"right uniform cosine",V[i].sum()/np.sqrt(128),
          "left projections F",F@U[:,i])
for key in ["conv6_w","conv6_b","conv5_w","conv5_b","attn_q"]:
    Q=np.asarray(W[key])
    print(key,"quantiles",np.quantile(Q,[0,.01,.1,.5,.9,.99,1]))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
print("conv6 row norm range",np.quantile(np.linalg.norm(K,axis=1),[0,.1,.5,.9,1]))
print("fc1 mean vs fc2 row correlations",np.array([np.corrcoef(s,f)[0,1] for f in F]))
print("fc1 bias vs fc2 row correlations",np.array([np.corrcoef(a,f)[0,1] for f in F]))
