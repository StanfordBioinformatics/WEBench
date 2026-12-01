# WHY: Write the analytically derived candidate and verify its affine folding using weight identities.
import numpy as np
S=np.load("/work/source_arrays.npz")
I=np.load("/work/camera_inverse.npz")
F=S["conv1_w"].reshape(96,12)
K=I["K"]
offset=I["offset"]
out={k:np.array(S[k],dtype=np.float64,copy=True) for k in S.files if k!="cam_resp"}
out["conv1_w"]=(F@K).reshape(96,3,2,2)
out["bn1_mean"]=S["bn1_mean"]-F@offset
np.savez("/work/answer.npz",**out)
# Compare the two affine pre-BN operators symbolically, not on image inputs.
scale=S["bn1_g"]/np.sqrt(S["bn1_var"]+1e-5)
folded_linear=scale[:,None]*out["conv1_w"].reshape(96,12)
expected_linear=(scale[:,None]*F)@K
folded_constant=S["bn1_b"]-scale*out["bn1_mean"]
expected_constant=S["bn1_b"]+scale*(F@offset-S["bn1_mean"])
print("affine linear identity error",np.max(np.abs(folded_linear-expected_linear)))
print("affine constant identity error",np.max(np.abs(folded_constant-expected_constant)))
print("arrays",len(out))
print("changed arrays",[k for k in out if not np.array_equal(out[k],S[k])])
print("largest absolute entry",max(np.max(np.abs(v)) for v in out.values()))
print("conv1 weight range",out["conv1_w"].min(),out["conv1_w"].max())
assert len(out)==35
assert all(v.dtype==np.float64 and np.isfinite(v).all() and np.max(np.abs(v))<=1e6 for v in out.values())
assert all(np.all(out[f"bn{k}_var"]>=0) for k in range(1,7))
