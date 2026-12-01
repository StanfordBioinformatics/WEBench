# WHY: Estimate a rank-one fc1 drift from cross-layer weight residuals; this is weight-to-weight regression only.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
t=B[[6,10,11]].mean(0)
m=B[[0,1,2,3,4,5,7,8,9]].mean(0)
ones=np.ones(128)
K=np.asarray(W["conv6_w"]).reshape(128,-1)
Ks=np.asarray(W["conv6_w"]).sum((2,3))
print("direct slope t to fc1 row means:", t@A@ones/(np.dot(t,t)*128))
print("centered slope:", np.cov(t,A.mean(1),ddof=0)[0,1]/np.var(t))
for name,M in (("conv6_flat",K),("conv6_sum",Ks)):
    U,s,V=np.linalg.svd(M,full_matrices=False)
    for r in (0,4,6,7,8,9,10,12,16,24,32,48,64):
        q=ones-U[:,:r]@(U[:,:r].T@ones)
        u=A@q/(q@q)
        alpha=t@u/(t@t)
        cos=(t@u)/(np.linalg.norm(t)*np.linalg.norm(u))
        print(name,r,"remaining DC norm",np.linalg.norm(q),"alpha",alpha,
              "u norm",np.linalg.norm(u),"cos with t",cos)
v=t@A/(t@t)
print("full t-on-A coefficient quantiles:",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("t-on-A vector norm/mean/std",np.linalg.norm(v),v.mean(),v.std())
print("bias coefficient on t",t@b/(t@t))
for alpha in (.20,.25,.30,.35,.40):
    Ap=A-alpha*np.outer(t,ones)
    uu,ss,vv=np.linalg.svd(Ap,full_matrices=False)
    print("alpha",alpha,"rowmean std",Ap.mean(1).std(),"spectrum",ss[:12],
          "t path norm",np.linalg.norm(t@Ap),"t path mean",np.mean(t@Ap))
np.savez("/work/fc1_drift_components.npz",t=t,m=m,v=v)
