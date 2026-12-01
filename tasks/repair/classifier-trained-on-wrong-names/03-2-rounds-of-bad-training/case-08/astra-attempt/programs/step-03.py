# WHY: Compare weight-only imbalance corrections and inspect dormant/learned neuron structure; no network is evaluated.
import numpy as np
D=np.load("/work/supplied_weights.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
groups=[[0,3,8,7],[1,5,11,2],[4,6,10,9]]
T=[7,2,9]; N=[0,1,3,4,5,6,8,10,11]
np.set_printoptions(precision=5,suppress=True,linewidth=180,threshold=2000)
am=A.mean(1); ac=am-am.mean()
G=np.array([B[g[-1]]-B[g[:-1]].mean(0) for g in groups])
q=G.mean(0); qc=q-q.mean()
bn=np.linalg.norm(B-B.mean(0),axis=0)
an=np.linalg.norm(A-am[:,None],axis=1)
print("Amean std",am.std(),"q mean/std",q.mean(),q.std())
print("regress am on q intercept", np.polyfit(q,am,1))
print("regress abias on q intercept",np.polyfit(q,a,1))
print("am and norm quantiles", np.percentile(am,[0,10,25,50,75,90,100]),np.percentile(an,[0,10,25,50,75,90,100]))
print("neurons sorted by outgoing norm: idx, Amean, centered Anorm, Bnorm, Bcontrast, Abias")
idx=np.argsort(bn)
print(np.c_[idx,am[idx],an[idx],bn[idx],q[idx],a[idx]])
print("correlations",np.corrcoef(np.array([am,a,bn,an,q,B.mean(0)])))
print("initial-noise norms for A and B",np.sqrt(128/384),np.sqrt(11/384))
# Center only the common collapse contrast in output rows.
d=np.full(12,-.25); d[T]=.75
Brow=B-d[:,None]*q.mean()
Bcenter=B-B.mean(1)[:,None]
for name,Bc in [("source",B),("collapse-row-center",Brow),("all-row-center",Bcenter)]:
    print("\n",name,"spectrum",np.linalg.svd(Bc,compute_uv=False))
    print("row norm",np.linalg.norm(Bc,axis=1))
    print("group contrast dot ones",np.array([Bc[g[-1]]-Bc[g[:-1]].mean(0) for g in groups]).sum(1))
    print("linear mean", (Bc@A).mean(1))
# First-layer shared-direction correction using the measured collapse direction.
c=(qc@ac)/(qc@qc)
db=qc*((qc@(a-a.mean()))/(qc@qc))
Ar=A-c*qc[:,None]
ar=a-db
print("\nshared A correction: coeff",c,"norm",np.linalg.norm(A-Ar))
print("repaired A svals",np.linalg.svd(Ar,compute_uv=False)[:15])
print("repaired am",np.percentile(Ar.mean(1),[0,10,25,50,75,90,100]), "bias std",ar.std())
print("A rowmean old/new and Bnorm correlation",np.corrcoef([am,Ar.mean(1),bn]))
print("fc1 weight/bias regression onto contrast centered G: means, stds, biases")
Gc=G-G.mean(1,keepdims=True)
C=np.linalg.lstsq(Gc.T,np.c_[A,a],rcond=None)[0]
print(np.c_[C[:,:128].mean(1),C[:,:128].std(1),C[:,128]])
print("regression on all contrast mean", np.linalg.lstsq(qc[:,None],np.c_[A,a],rcond=None)[0])
