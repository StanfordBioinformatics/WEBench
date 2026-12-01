# WHY: Normalize covariance-weighted kernel norms using weight-derived operators, then verify submission properties.
import numpy as np
from pathlib import Path
src=np.load("/work/source_weights.npz")
op=np.load("/work/final_operator_diagnostics.npz")
a=dict(np.load("/work/answer.npz"))
np.savez("/work/unnormalized_inverse.npz",**a)
w0=src["conv1_w"].reshape(32,45).T
w1=a["conv1_w"].reshape(32,45).T
old_norm2=np.sum(w0*(op["G"]@w0),axis=0)
new_norm2=np.sum(w1*(op["H"]@w1),axis=0)
gain=np.sqrt(old_norm2/new_norm2)
w1=w1*gain[None,:]
a["conv1_w"]=w1.T.reshape(32,3,3,5).astype(np.float64)
a["conv1_b"]=(src["conv1_b"]+op["m_source"]@w0-op["m_camera"]@w1).astype(np.float64)
keys=[k for k in src.files if not k.startswith("cam_")]
assert set(a)==set(keys)
for k in keys:
    assert a[k].shape==src[k].shape
    assert a[k].dtype==np.float64
    assert np.isfinite(a[k]).all()
    assert np.max(np.abs(a[k]))<=1e6
    if k not in ("conv1_w","conv1_b"):
        assert np.array_equal(a[k],src[k])
np.savez("/work/answer.npz",**a)
print("normalisation factors:",np.round(gain,4))
print("largest submitted magnitude:",max(np.max(np.abs(v)) for v in a.values()))
print("norm equality maximum relative error:",
      np.max(abs(np.sum(w1*(op["H"]@w1),axis=0)/old_norm2-1)))
print("17 float64 arrays saved; 15 downstream arrays unchanged.")
print("No network executions or photograph tests have been performed.")
