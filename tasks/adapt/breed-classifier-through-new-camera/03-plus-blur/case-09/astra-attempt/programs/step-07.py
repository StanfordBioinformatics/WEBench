# WHY: Write the final network using the stated analytic first-layer transformation.
import numpy as np
A=np.load("/work/source_arrays.npz")
D=np.load("/work/boundary_design.npz")
C=np.load("/work/final_calibration.npz")
names=[
    "conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
    "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
    "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"
]
answer={k:np.array(A[k],dtype=np.float64,copy=True) for k in names}
wd=D["w_equalized"]
B,d=C["B"],C["d"]
answer["conv1_w"]=np.einsum("oci,cj->oji",wd,B).reshape(32,3,3,5)

centers=np.arange(0,64,2)
vh=np.mean((centers[:,None]+np.arange(-1,2)>=0)&
           (centers[:,None]+np.arange(-1,2)<64),axis=0)
vw=np.mean((centers[:,None]+np.arange(-2,3)>=0)&
           (centers[:,None]+np.arange(-2,3)<64),axis=0)
coverage=np.outer(vh,vw).ravel()
bias_correction=np.einsum("oci,c,i->o",wd,d,coverage)
answer["conv1_b"]=A["conv1_b"]+bias_correction
for k in names:
    answer[k]=np.asarray(answer[k],dtype=np.float64)
    assert answer[k].shape==A[k].shape
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k]))<=1e6
np.savez("/work/answer.npz",**answer)

print("Saved /work/answer.npz")
print("Array count:",len(answer))
print("Parameter count:",sum(v.size for v in answer.values()))
print("Maximum coefficient magnitude:",max(np.max(np.abs(v)) for v in answer.values()))
print("conv1 weight norm:",np.linalg.norm(answer["conv1_w"]))
print("conv1 bias correction range:",bias_correction.min(),bias_correction.max())
print("Unchanged arrays:",[k for k in names if np.array_equal(answer[k],A[k])])
print("Float32 conversion finite:",all(np.isfinite(v.astype(np.float32)).all() for v in answer.values()))
