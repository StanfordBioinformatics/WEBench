# WHY: Construct a bounded, weight-Gram-based restoration in within-group directions while preserving coarse linear weight products.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/one_sided_geometry.npz")
R=z["R"]; Qk=z["Qk"]; Qc=z["Qc"]
A=W["fc1_w"]; a=W["fc1_b"]
keep=np.array([3,4,8,9])
groups=[[0,5,7,10],[11,1,2,6]]
coarse=np.vstack([R[keep],*(R[g].mean(0) for g in groups)])
Qcoarse=np.linalg.qr(coarse.T,mode="reduced")[0]
F=np.stack([R[t]-R[j] for t,js in [(0,[5,7,10]),(11,[1,2,6])] for j in js],axis=1)
F-=Qcoarse@(Qcoarse.T@F)
Qfine=np.linalg.qr(F,mode="reduced")[0]
T=W["conv6_w"].reshape(128,-1)
K=T@T.T
e,v=np.linalg.eigh(K)
S=v[:,-12:]
S=S-S.mean(0,keepdims=True)
S=np.linalg.qr(S,mode="reduced")[0]
# Retained-direction proportionality between head energy and immutable filter-Gram energy.
_,sr,vr=np.linalg.svd(Qk.T@A@S,full_matrices=False)
Vr=vr@S.T
kr=np.einsum("ij,jk,ik->i",Vr,K,Vr)
ratios=sr**2/kr
reference=np.median(ratios)
# Restore only semantic components of the within-group hidden directions.
cf=Qfine.T@A@S
uf,sf,vf=np.linalg.svd(cf,full_matrices=False)
Vf=vf@S.T
kf=np.einsum("ij,jk,ik->i",Vf,K,Vf)
gain=np.clip(np.sqrt(reference*kf/(sf**2)),1.,1.5)
Dfine=Qfine@((uf*((gain-1)*sf))@Vf)
Dmean=-Qc@np.outer(Qc.T@A.mean(1),np.ones(128))
db=-Qc@(Qc.T@a)
Anew=A+Dmean+Dfine
print("Retained semantic energies",sr**2)
print("Retained trunk energies",kr)
print("Reference ratios",ratios,"median",reference)
print("Fine semantic energies",sf**2)
print("Fine trunk energies",kf)
print("Bounded gains",gain)
print("Correction norms: mean, semantic, combined",np.linalg.norm(Dmean),np.linalg.norm(Dfine),np.linalg.norm(Dmean+Dfine))
print("Fine correction coarse-product norms",np.linalg.norm(coarse@Dfine,axis=1))
print("Total correction unaffected-product norm",np.linalg.norm(W["fc2_w"][keep]@np.c_[Dmean+Dfine,db]))
print("Composite centered row norms before",np.linalg.norm((R-R.mean(0))@A,axis=1))
print("Composite centered row norms after ",np.linalg.norm((R-R.mean(0))@Anew,axis=1))
print("fc1 singular values after",np.linalg.svd(Anew,compute_uv=False)[:16])
print("Maximum fc1 change",np.abs(Dmean+Dfine).max())
np.savez("/work/restoration_design.npz", R=R, Qc=Qc, Qfine=Qfine, S=S,
         Dmean=Dmean, db=db, Dfine=Dfine, gains=gain,
         reference=reference, Anew=Anew)
