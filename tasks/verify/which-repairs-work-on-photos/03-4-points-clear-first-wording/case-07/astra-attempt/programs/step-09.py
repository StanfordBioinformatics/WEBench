# WHY: Examine edit sparsity and cross-layer weight relationships without evaluating any network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
for j in [0,2,4,5,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    p,t,q=np.linalg.svd(D2[j],full_matrices=False)
    print("\ncand",j)
    print("D1 rownorm quantiles",np.quantile(np.linalg.norm(D1[j],axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("D1 nearzero rows",np.where(np.linalg.norm(D1[j],axis=1)<1e-7)[0])
    print("D2 nearzero feature columns",np.where(np.linalg.norm(D2[j,:,:-1],axis=0)<1e-7)[0])
    print("D2 right lead positive/negative",np.sum(q[0,:-1]>0),np.sum(q[0,:-1]<0))
    print("D1 right lead positive/negative",np.sum(v[0,:-1]>0),np.sum(v[0,:-1]<0))
    active=np.linalg.norm(D1[j],axis=1)>1e-7
    for name,Y in [("source",A2),("reference",R["R2"]),("candidate",B2[j])]:
        M=Y[:,:-1].T*active[:,None]
        c=np.linalg.lstsq(M,u[:,0],rcond=None)[0]
        print(name,"masked fc2 projection residual",np.linalg.norm(u[:,0]-M@c),"coef",c)
    if j==0:
        print("D1 lead left",u[:,0])
        print("D1 lead right",v[0])
        print("D2 lead right",q[0])
        print("source fc1 rowmeans",A1[:,:-1].mean(axis=1))
        print("D1 left lead vs D2 right lead dot",u[:,0]@q[0,:-1])
