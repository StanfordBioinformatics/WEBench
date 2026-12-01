# WHY: Fit statistical relationships between weight tensors only, to identify candidate nuisance directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
s=[0,2,5]; l=[1,3,4,6,7,8,9,10,11]
q=B[s].mean(0); m=B.mean(0); a=A.mean(1); d=q-B[l].mean(0)
print("means/std: a,q,m,d",[(x.mean(),x.std()) for x in [a,q,m,d]])
print("corr a,q,m,d,b\n",np.corrcoef([a,q,m,d,b]))
models={
 "1+m":np.array([np.ones(128),m]).T,
 "1+a":np.array([np.ones(128),a]).T,
 "1+m+a":np.array([np.ones(128),m,a]).T,
 "1+m+a+b":np.array([np.ones(128),m,a,b]).T,
 "m+a":np.array([m,a]).T}
for name,X in models.items():
    beta=np.linalg.lstsq(X,d,rcond=None)[0]
    residual=d-X@beta
    print("d model",name,"coef",beta,"residual norm",np.linalg.norm(residual),"fraction",np.linalg.norm(X@beta)**2/np.linalg.norm(d)**2,
          "res quantiles",np.quantile(residual,[0,.1,.5,.9,1]))
for X,name in [(np.array([np.ones(128),q]).T,"1+q"),
               (np.array([np.ones(128),d]).T,"1+d"),
               (np.array([np.ones(128),q,m]).T,"1+q+m"),
               (np.array([np.ones(128),q,np.linalg.norm(B-B.mean(0),axis=0)]).T,"1+q+contrastnorm")]:
    beta=np.linalg.lstsq(X,a,rcond=None)[0]
    print("a model",name,"coef",beta,"resstd",np.std(a-X@beta))
H=np.eye(12)-np.ones((12,12))/12
X=models["1+m+a"]
P=X@np.linalg.pinv(X)
for name,C in [("raw",H@B),("all-project",H@B@(np.eye(128)-P)),
               ("status-project",H@B-np.outer(np.isin(np.arange(12),s).astype(float)-.25,d@P))]:
    print(name,"rowmeans",C.mean(1),"row norm",np.linalg.norm(C,axis=1),"singular",np.linalg.svd(C,compute_uv=False))
    print("group sink-others norm",[np.linalg.norm(C[g[0]]-C[g[1:]].mean(0)) for g in [[0,1,3,10],[2,6,7,9],[5,4,8,11]]])
print("A column-sum vs conv6 weight moments")
c=A.mean(0)
mom=np.array([W['conv6_b'], W['attn_q'], W['conv6_w'].mean((1,2,3)), np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1),c])
print(np.corrcoef(mom))
