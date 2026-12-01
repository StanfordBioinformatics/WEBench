# WHY: Estimate broad fc2 offsets from cross-layer parameter Gram geometry.
# This is a least-squares comparison between weight tensors, not a fit to network behavior.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
n=128
e=np.ones(n)/np.sqrt(n)
p=np.eye(n)-np.outer(e,e)
r=v@p
g=r.T@r
mask=~np.eye(n,dtype=bool)
for variant,ff in [("full fc1",f),("row-centered fc1",f@p)]:
    k=ff@ff.T
    kc=p@k@p
    alpha=(kc[mask]@g[mask])/(g[mask]@g[mask])
    target=p@k@e
    oldmean=np.linalg.lstsq(r.T,target,rcond=None)[0]/(alpha*np.sqrt(n))
    print(variant,"Gram scale",alpha)
    print("inferred source fc2 means",oldmean)
    print("final minus inferred source means",v.mean(axis=1)-oldmean)
    print("cross-block relative residual",np.linalg.norm(r.T@(oldmean*alpha*np.sqrt(n))-target)/np.linalg.norm(target))
# Retain only leading fc1 singular components to test stability of the same parameter estimate.
u,s,t=np.linalg.svd(f@p,full_matrices=False)
for rank in [3,6,9,12,16,24,32,48,64,96]:
    k=(u[:,:rank]*s[:rank]**2)@u[:,:rank].T
    kc=p@k@p
    alpha=(kc[mask]@g[mask])/(g[mask]@g[mask])
    oldmean=np.linalg.lstsq(r.T,p@k@e,rcond=None)[0]/(alpha*np.sqrt(n))
    print("rank",rank,"scale",round(alpha,3),"estimated offsets",v.mean(axis=1)-oldmean)
# Summarize already-returned EXECUTE outputs only.
z=[]
for i in range(1,5):
    a=np.load(f"/work/pass_{i}.npz")
    print("pass",i,"saved keys",a.files)
    z.append(a[a.files[0]])
z=np.concatenate(z)
print("probe winning-label counts",np.bincount(z.argmax(axis=1),minlength=12))
print("probe per-label maximum logits",z.max(axis=0))
