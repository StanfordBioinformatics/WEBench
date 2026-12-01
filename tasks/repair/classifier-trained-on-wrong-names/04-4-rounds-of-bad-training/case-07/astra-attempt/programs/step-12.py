# WHY: FINAL_WEIGHT_AUDIT — write the chosen analytic repair and verify its schema, rank, and weight-space invariants.
import numpy as np
z=np.load("/work/head.npz")
p=np.load("/work/affine_head.npz")
A=z["A"]; B=z["B"]
u=p["u"]; v=p["v"]; r=p["r"]
w=[0,1,10]; l=[2,3,4,5,6,7,8,9,11]
t=np.full(12,-.25,dtype=np.float64);t[w]=.75
db=float(B[w,-1].mean()-B[l,-1].mean())

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=u; V1[:,0]=v
U2[:,0]=-t; V2[:,0]=np.r_[r,db]
out={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
np.savez("/work/answer.npz",**out)

dA=U1@V1.T; dB=U2@V2.T
Ar=A+dA; Br=B+dB
assert all(x.dtype==np.float64 and np.isfinite(x).all() for x in out.values())
assert sum(x.size for x in out.values())==4776
assert np.max(np.abs(Ar-p["A"]))<1e-14
assert np.max(np.abs(Br-p["B"]))<1e-14
assert np.max(np.abs(dA[:,:128]-dA[:,[0]]))<1e-14
assert np.max(np.abs(dB[l]-dB[l[0]]))<1e-14

m=Ar[:,:128].mean(1)
d=Br[w,:128].mean(0)-Br[l,:128].mean(0)
print("FINAL_WEIGHT_AUDIT")
print("file: /work/answer.npz")
print("keys/shapes/dtypes:",[(n,x.shape,str(x.dtype)) for n,x in out.items()])
print("number count:",sum(x.size for x in out.values()))
print("edit ranks:",np.linalg.matrix_rank(dA),np.linalg.matrix_rank(dB))
print("edit Frobenius norms:",np.linalg.norm(dA),np.linalg.norm(dB))
print("restored broad contrast mean/std:",d.mean(),d.std())
print("contrast/incoming-rowmean correlation:",np.corrcoef(d,m)[0,1])
print("minimum estimated broad suppression:",r.min())
print("No network executions or photograph accuracy tests were performed.")
