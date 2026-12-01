# WHY: Finalize the targeted weight-only repair and verify its algebra, ranks, dtype, and schema.
import numpy as np
R=np.load("/work/repair_design.npz")
F=np.load("/work/final_design_parameters.npz")
q=R["q"];qnew=F["qnew"];d=R["d"];delta=F["delta"]
lost=[0,1,2,3,4,5,8,10,11];kept=[6,7,9]
bias_drift=W["fc2_b"][kept].mean()-W["fc2_b"][lost].mean()
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=delta
V1[:,0]=1.
U2[:,0]=-d
V2[:,0]=np.r_[q-qnew,bias_drift]
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
E1=U1@V1.T;E2=U2@V2.T
C=np.load("/work/head_geometry.npz")["C"]
G=np.load("/work/head_geometry.npz")["G"]
print("FINALIZE MINIMAL REPAIR")
print("fc1 drift coefficient",float(F["alpha"]))
print("edit ranks",np.linalg.matrix_rank(E1),np.linalg.matrix_rank(E2))
print("edit Frobenius norms",np.linalg.norm(E1),np.linalg.norm(E2))
print("lost-only contrast change",np.linalg.norm(C[[0,1,3,4,6,7]]@E2))
print("between-group contrast change",np.linalg.norm((G-G.mean(0))@E2))
print("fc1 per-parameter edit range",E1.min(),E1.max())
print("fc2 per-parameter edit range",E2.min(),E2.max())
with np.load("/work/answer.npz") as z:
    print("schema",[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
    print("submitted numbers",sum(z[k].size for k in z.files))
    print("all finite",all(np.isfinite(z[k]).all() for k in z.files))
