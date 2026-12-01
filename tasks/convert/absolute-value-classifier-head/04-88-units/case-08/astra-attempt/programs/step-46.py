# WHY: Build a contrast-preserving candidate from weights and covariance only.
# No EXECUTE outputs, activations, labels, or errors are read by this construction.
import numpy as np
from scipy.linalg import helmert
Z=np.load("/work/source_arrays.npz");S=Z["S"];b=Z["b"];A=Z["A"];c=Z["c"];lo=Z["lo"];hi=Z["hi"]
st=np.load("/work/statistics.npz");mu=st["mu"];cov=st["cov"]
cg=np.load("/work/contrast_geometry.npz");R=cg["R"];O=cg["O"];B=cg["B"];H=cg["H"]
dec=np.load("/work/decomposition.npz");aff=dec["aff"];ci=dec["cancel"].ravel();dead=np.array([108,124])
order=np.argsort(cg["contrast"]);drop=order[:2];keep=np.setdiff1d(np.arange(len(R)),drop)
m=R[:,:128]@mu+R[:,128]
s2=np.einsum("ij,jk,ik->i",R,H,R)
mid=(np.abs(m)+np.sqrt(np.maximum(s2,0)))/2
k=c+.5*A@b+.5*A[:,aff]@b[aff]-.5*A[:,dead]@b[dead]
cm=S[ci]@mu+b[ci]
cs=np.einsum("ij,jk,ik->i",S[ci],cov,S[ci])+cm*cm
k=k+.25*A[:,ci]@(np.abs(cm)+np.sqrt(np.maximum(cs,0)))+O[:,drop]@mid[drop]
Q=helmert(12,full=False).T
F=Q.T@B
meanrow=B.mean(axis=0)
t=np.linalg.solve(F@cov@F.T,F@cov@meanrow)
L=Q+np.ones((12,1))*t[None,:]
Br=L@F
lower=np.maximum(F,0)@lo+np.minimum(F,0)@hi
shift=1-lower
V=np.vstack([R[keep,:128],F]);d=np.concatenate([R[keep,128],shift])
C=np.column_stack([O[:,keep],L])
e=k+(B-Br)@mu-L@shift
np.savez("/work/candidate_contrast.npz",V=V.astype(np.float64),d=d.astype(np.float64),
         C=C.astype(np.float64),e=e.astype(np.float64))
P=np.eye(12)-np.ones((12,12))/12
print("folded groups",cg["groups"][drop].tolist())
print("shape",V.shape,C.shape)
print("affine contrast residual norm",np.linalg.norm(P@(B-Br)))
print("affine shared-error RMS from covariance",
      np.sqrt(np.trace((B-Br)@cov@(B-Br).T)/12))
print("max weight",max(np.max(np.abs(tensor)) for tensor in (V,d,C,e)))
X=np.load("/work/calibration.npy");perm=np.load("/work/evaluation_order.npy")
for i in range(10):
    np.save(f"/work/contrast_test_{i:02d}.npy",X[perm[16*i:min(16*i+16,152)]])
