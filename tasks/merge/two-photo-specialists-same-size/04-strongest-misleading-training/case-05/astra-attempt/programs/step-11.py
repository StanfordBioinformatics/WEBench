# WHY: Define a weight-only merge plan and inspect its affine-factorization spectra.
import numpy as np
cl=np.load("/work/update_clusters.npz")
diag=np.load("/work/weight_diagnostics.npz")
plans={}
for p in ["A","B"]:
    L6=np.where(diag[p+"_coeff"]<-.85)[0]
    c6lab=cl[p+"_conv6_k4"] if p=="A" else cl[p+"_conv6_k6"]
    target_size=51 if p=="A" else 55
    eligible=[np.where(c6lab==k)[0] for k in set(c6lab) if sum(c6lab==k)==target_size]
    # The quiet-update cluster is the one with the smaller median conv6 delta.
    Czero=min(eligible,key=lambda ix:np.median(diag[p+"_dc"][ix]))
    downstream=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=0)
    D6=np.setdiff1d(Czero[downstream[Czero]<.6],L6)
    N6=np.setdiff1d(np.arange(128),np.r_[L6,D6])

    labs=cl[p+"_fc1_k6"]
    k=max(set(labs),key=lambda k:sum(labs==k))
    L1=np.where(labs==k)[0]
    F=W[p+"_fc1_w"]
    change=np.linalg.norm(F-W["base_fc1_w"],axis=1)
    direction=np.zeros(128);direction[L6]=1
    projection=F@direction
    extra=np.where((change<.4)&(projection>.5)&(F.sum(1)>0))[0]
    L1=np.union1d(L1,extra)
    dead_clusters=[np.where(labs==k)[0] for k in set(labs)
                   if np.median(F[np.where(labs==k)[0]].sum(1))<-.5
                   and np.median(change[np.where(labs==k)[0]])<.4]
    seed=np.concatenate(dead_clusters) if dead_clusters else np.array([],dtype=int)
    D1=np.setdiff1d(np.union1d(seed,np.where((change<.5)&(F.sum(1)<0))[0]),L1)
    N1=np.setdiff1d(np.arange(128),np.r_[L1,D1])
    plans[p]={k:v for k,v in locals().copy().items() if k in ["L6","D6","N6","L1","D1","N1"]}
    print(p,{k:len(v) for k,v in plans[p].items()})
    for k,v in plans[p].items():print(k,v)
np.savez("/work/merge_plan.npz",**{p+"_"+k:v for p,d in plans.items() for k,v in d.items()})
n6=sum(len(plans[p]["N6"]) for p in plans)
n1=sum(len(plans[p]["N1"]) for p in plans)
r6=128-n6-1;r1=128-n1-1
print("Total retained nonlinear conv6/fc1:",n6,n1,"affine ranks:",r6,r1)

T=np.array([[int(0<=r-k+3<8) for r in range(8)] for k in range(7)],dtype=float)
mat=[]; scales=[]
for p,d in plans.items():
    F=W[p+"_fc1_w"];O=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    R=np.vstack([F[d["N1"]],O[:,d["L1"]]@F[d["L1"]]])
    M=R[:,d["L6"]]@W[p+"_conv6_w"].reshape(128,-1)[d["L6"]]
    eff=np.einsum("nik,kr->nir",M.reshape(-1,128,7),T).reshape(len(M),-1)
    scale=np.r_[np.linalg.norm(O[:,d["N1"]],axis=0),np.ones(8)]
    mat.append(eff);scales.append(scale)
M=np.vstack(mat);scl=np.concatenate(scales)
U,s,V=np.linalg.svd(M*scl[:,None],full_matrices=False)
print("Weighted affine conv6 spectrum",np.round(s,5))
print("conv6 relative discarded Frobenius norm",np.linalg.norm(s[r6:])/np.linalg.norm(s))
np.savez("/work/affine_factor_plan.npz",T=T,M=M,scale=scl,V=V[:r6],s=s)
