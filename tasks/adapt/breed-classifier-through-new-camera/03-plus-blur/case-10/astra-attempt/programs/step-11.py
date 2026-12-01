# WHY: Apply an analytic bias correction from weight-derived RGB means and boundary kernel-sum differences.
import numpy as np
d=np.load("/work/source_arrays.npz")
f=np.load("/work/final_design_diagnostics.npz")
g=np.load("/work/final_gamma_diagnostics.npz")
mu=np.load("/work/bias_mean_diagnostic.npz")["theta"][:3]
H=f["H"].reshape(32,3,3,5)
K=d["conv1_w"]
vy=np.array([31/32,1,1])
vx=np.array([31/32,31/32,1,1,31/32])
affine_delta=np.einsum("ochw,c,h,w->o",H,g["input_offset"],vy,vx)
padding_delta=np.einsum("ochw,c,h,w->o",K-H,mu,vy,vx)
answer=dict(np.load("/work/answer.npz"))
answer["conv1_b"]=d["conv1_b"]+affine_delta+padding_delta
assert len(answer)==17
for name,a in answer.items():
    assert a.dtype==np.float64 and a.shape==d[name].shape
    assert np.isfinite(a).all() and np.abs(a).max()<=1e6
    if name not in ["conv1_w","conv1_b"]:
        assert np.array_equal(a,d[name])
np.savez("/work/answer.npz",**answer)
print("Padding bias correction min/max:",padding_delta.min(),padding_delta.max())
print("Final tensor count:",len(answer))
print("Total parameter count:",sum(a.size for a in answer.values()))
print("Maximum submitted magnitude:",max(np.abs(a).max() for a in answer.values()))
print("Only conv1_w and conv1_b differ from the source.")
