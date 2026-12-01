# WHY: Measure algebraic incoming/outgoing alignment and weight-tensor cancellation, without evaluating any input.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
W=np.load("/work/source_weights.npz")
C=W["conv6_w"].astype(float).reshape(128,-1)
s=W["bn6_gamma"]/np.sqrt(W["bn6_var"]+1e-5)
A=C*s[:,None]
F=W["fc1_w"].astype(float)
n=np.linalg.norm(A,axis=1); U=A/n[:,None]; V=F*n[None,:]
ci=U@U.T
fn=np.linalg.norm(F,axis=0)
co=F.T@F/fn[:,None]/fn[None,:]
tri=np.tril_indices(128,-1)
print("incoming versus outgoing cosine correlation",np.corrcoef(ci[tri],co[tri])[0,1])
print("closest opposite cos quantiles",np.quantile(ci.min(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("F sum norm / F norm",np.linalg.norm(F.sum(axis=1))/np.linalg.norm(F))
for name,M in [("FA",F@A),("FC2_FA",W["fc2_w"]@F@A),("FA_height_sum",(F@A).reshape(128,128,7).sum(axis=2))]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular",np.round(sv[:30],4))
    print("energy k5,10,15,20", [float(np.sum(sv[:k]**2)/np.sum(sv**2)) for k in [5,10,15,20]])
G=V.T@V
for deg in [0,1,2,3,4]:
    print("weight-moment tensor squared norm degree",deg, np.sum(G * ci**deg))
for k in [10,15,20,25,30,40]:
    from scipy.cluster.vq import kmeans2
    best=None
    for seed in range(12):
        cen,lab=kmeans2(U,k,iter=80,minit="++",seed=seed)
        loss=np.sum((U-cen[lab])**2)
        if best is None or loss<best[0]: best=(loss,cen,lab)
    loss,cen,lab=best
    sizes=np.bincount(lab,minlength=k)
    print("clusters",k,"direction SSE",loss,"sizes",sizes)
for l in [5,6]:
    print("layer",l)
    for name in ["gamma","beta","mean","var"]:
        v=W[f"bn{l}_{name}"]
        print(name,np.quantile(v,[0,.1,.5,.9,1]))
print("FC1 positive fraction",np.mean(F>0))
print("FC1 row sums quantiles",np.quantile(F.sum(axis=1),[0,.1,.5,.9,1]))
