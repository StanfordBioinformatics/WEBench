# WHY: final_design — write the chosen analytic conversion and verify weight-level invariants.
import numpy as np
z=np.load("/work/source_weights.npz")
p=np.load("/work/prior_projection.npz")
d=np.load("/work/norm_design.npz")

# Restore lost norm without shrinking already adequate projected filters.
gain=np.maximum(1.0,d["gain_total"])
k=d["base"]+gain[:,None]*d["ac"]
new_w=k.reshape(32,3,1,3).astype(np.float64)
new_b=z["conv1_b"].astype(np.float64).copy()
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)

with np.load("/work/answer.npz") as a:
    assert set(a.files)=={"conv1_w","conv1_b"}
    assert a["conv1_w"].shape==(32,3,1,3)
    assert a["conv1_b"].shape==(32,)
    assert all(a[n].dtype==np.float64 for n in a.files)
    assert all(np.isfinite(a[n]).all() and np.abs(a[n]).max()<=1e6 for n in a.files)
    assert np.array_equal(a["conv1_b"],z["conv1_b"])
    dc_error=np.max(np.abs(a["conv1_w"].sum(axis=(2,3))-p["dc"]))
    k32=a["conv1_w"].astype(np.float32).astype(np.float64).reshape(32,9)
    norm_ratio=np.sqrt(np.einsum("ij,jk,ik->i",k32,p["V"],k32)/p["vs"])
    print("Saved /work/answer.npz")
    print("Maximum absolute weight:",np.abs(a["conv1_w"]).max())
    print("RGB DC-sum error:",dc_error)
    print("RGB DC-sum error after float32 rounding:",
          np.max(np.abs(k32.reshape(32,3,3).sum(axis=2)-p["dc"])))
    print("Modelled kernel-norm ratios after float32 rounding:",
          np.round(norm_ratio,5))
    print("Biases unchanged:",np.array_equal(a["conv1_b"],z["conv1_b"]))
    print("All schema and finite-value assertions passed.")
