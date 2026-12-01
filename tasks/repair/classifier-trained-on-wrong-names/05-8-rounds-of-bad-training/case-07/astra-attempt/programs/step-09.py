# WHY: Encode the stated weight-only repair in the required low-rank submission format and verify its algebraic reconstruction.
import numpy as np
r=np.load("/work/repair_estimates.npz")
Q=np.load("/work/weight_basis.npz")["Q"]
A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)

Anew=r["A"]; anew=r["a"]
scales=np.ones(12,dtype=np.float64)
scales[[3,6,9]]=r["gains"]
# Retain the source's class-common output component, which cannot affect argmax.
Bnew=Q.T@(scales[:,None]*(Q@r["B"]))+B.mean(0,keepdims=True)
bnew=Q.T@(scales*(Q@r["b"]))

delta1=np.c_[Anew-A,anew-a]
u,s,vt=np.linalg.svd(delta1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:3]=u[:,:3]*np.sqrt(s[:3])
V1[:,:3]=vt[:3].T*np.sqrt(s[:3])
delta2=np.c_[Bnew-B,bnew-b]
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(delta2.T,dtype=np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

print("fc1 edit singular values:",s[:8])
print("fc1 reconstruction max error:",np.max(np.abs(U1@V1.T-delta1)))
print("fc2 reconstruction max error:",np.max(np.abs(U2@V2.T-delta2)))
print("edit Frobenius norms:",np.linalg.norm(delta1),np.linalg.norm(delta2))
print("contrast gains:",r["gains"])
print("fc1 repaired weight mean/std:",Anew.mean(),Anew.std())
print("fc2 repaired weight mean/std:",Bnew.mean(),Bnew.std())
with np.load("/work/answer.npz") as z:
    print("schema:",[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
    print("submitted numbers:",sum(z[k].size for k in z.files))
    print("all finite:",all(np.isfinite(z[k]).all() for k in z.files))
