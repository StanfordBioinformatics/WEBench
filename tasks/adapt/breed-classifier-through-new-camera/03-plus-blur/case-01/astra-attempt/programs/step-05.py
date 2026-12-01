# WHY: Construct the candidate by the stated analytic transformations and report
# kernel-space diagnostics only. No network is evaluated or fitted.
import numpy as np
z=np.load("/work/source_arrays.npz")
dsg=np.load("/work/finite_operator_design.npz")
names=[k for k in z.files if not k.startswith("cam_")]
ans={k:np.asarray(z[k],dtype=np.float64).copy() for k in names}
Q=dsg["QN"]
L=dsg["L"]
d=dsg["d"]
ans["conv1_w"]=np.einsum("oihw,ic->ochw",Q,L)
ans["conv1_b"]=z["conv1_b"]+np.einsum("oihw,i->o",Q,d)
np.savez("/work/answer.npz",**ans)

K=z["conv1_w"].reshape(32,3,15)
QN=Q.reshape(32,3,15)
C,H,G=(dsg[k] for k in ("C","H","G"))
rgb=.1*np.eye(3)+.9*np.ones((3,3))
def inner(X,Y,M):
    return np.einsum("oci,cd,odj,ij->o",X,rgb,Y,M)
srcE=inner(K,K,C)
err0=srcE+inner(K,K,G)-2*inner(K,K,H)
err1=srcE+inner(QN,QN,G)-2*inner(QN,K,H)
print("RMS relative kernel-operator error, uncorrected blur:",
      np.sqrt(err0.sum()/srcE.sum()))
print("RMS relative kernel-operator error, compensated blur:",
      np.sqrt(err1.sum()/srcE.sum()))
print("Maximum RGB DC-sum difference:",
      np.max(np.abs(Q.sum(axis=(2,3))-z["conv1_w"].sum(axis=(2,3)))))
print("Maximum relative filter squared-norm difference:",
      np.max(np.abs(inner(QN,QN,G)/srcE-1)))
print("conv1 weight range:",ans["conv1_w"].min(),ans["conv1_w"].max())
print("conv1 bias range:",ans["conv1_b"].min(),ans["conv1_b"].max())
print("Unchanged later tensors:",
      all(np.array_equal(ans[k],z[k]) for k in names if not k.startswith("conv1_")))
print("File tensor count:",len(ans))
print("All float64 and finite:",
      all(a.dtype==np.float64 and np.isfinite(a).all() for a in ans.values()))
print("Maximum absolute entry:",max(np.abs(a).max() for a in ans.values()))
