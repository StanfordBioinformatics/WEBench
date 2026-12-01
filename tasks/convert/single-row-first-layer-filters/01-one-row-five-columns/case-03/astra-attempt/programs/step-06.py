# WHY: Write the selected weight-only conversion and audit its schema, DC gains, norm constraints, and kernel approximation error.
import numpy as np
from pathlib import Path
D=np.load("/work/source_weights.npz")
R=np.load("/work/row_projection_design.npz")
wf=D["conv1_w"].reshape(32,3,15)
target=R["corrected"]
C,Cr,Cc=R["C"],R["Cr"],R["Cc"]
row=np.arange(5,10)
def q(v):
    return np.einsum("oci,cd,ij,odj->o",v,Cc,Cr,v)
def error(v):
    cross=np.einsum("oci,cd,ij,odj->o",v,Cc,C[row,:],wf)
    return R["qfull"]+q(v)-2*cross
importance=np.sum(D["conv2_w"]**2,axis=(0,2,3))
den=np.dot(importance,R["qfull"])
print("Successor-weighted relative squared kernel error:")
for name in ("row_sum","projection","corrected"):
    print(name, float(np.dot(importance,error(R[name]))/den))
out_w=np.asarray(target[:,:,None,:],dtype=np.float64)
out_b=np.array(D["conv1_b"],dtype=np.float64,copy=True)
assert out_w.shape==(32,3,1,5) and out_b.shape==(32,)
assert np.isfinite(out_w).all() and np.isfinite(out_b).all()
assert max(np.max(np.abs(out_w)),np.max(np.abs(out_b)))<=1e6
assert np.array_equal(out_b,D["conv1_b"])
np.savez("/work/answer.npz",conv1_w=out_w,conv1_b=out_b)
print("Saved:",Path("/work/answer.npz").stat().st_size,"bytes")
print("Shapes and dtypes:",out_w.shape,out_w.dtype,out_b.shape,out_b.dtype)
print("Maximum colour/DC discrepancy:",
      float(np.max(np.abs(out_w.sum(axis=(2,3))-D["conv1_w"].sum(axis=(2,3))))))
print("Maximum even-component norm relative discrepancy:",
      float(np.max(np.abs(q(target)/R["qeven"]-1))))
print("Prediction tests run: none.")
