# WHY: Finalize the selected weight-only design and audit its effective float32 coefficients.
import numpy as np
from pathlib import Path
c=np.load("/work/composed_variant.npz")
w=c["conv1_w"].astype(np.float32).astype(np.float64)
b=c["conv1_b"].astype(np.float64)
np.savez("/work/answer.npz",conv1_w=w,conv1_b=b)
z=np.load("/work/source_weights.npz")
des=np.load("/work/projection_design.npz")
Q=des["Q"]; C=des["C"]; Ct=des["Ct"]; scales=des["scales"]
v=des["source_modes"]
vt=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,9)
Es=np.einsum("oki,kij,okj,k->o",v,C,v,scales)
Et=np.einsum("oki,kij,okj,k->o",vt,Ct,vt,scales)
with np.load("/work/answer.npz") as a:
    assert set(a.files)=={"conv1_w","conv1_b"}
    assert a["conv1_w"].shape==(32,3,3,3)
    assert a["conv1_b"].shape==(32,)
    for name in a.files:
        assert a[name].dtype==np.float64
        assert np.isfinite(a[name]).all()
        assert np.max(np.abs(a[name]))<=1e6
print("Final file:",Path("/work/answer.npz").stat().st_size,"bytes")
print("Bias identical:",np.array_equal(b,z["conv1_b"]))
print("Float32-effective max DC error:",
      np.max(np.abs(w.sum(axis=(2,3))-z["conv1_w"].sum(axis=(2,3)))))
print("Float32-effective max relative quadratic-norm error:",
      np.max(np.abs(Et/Es-1)))
print("Max coefficient magnitude:",np.max(np.abs(w)))
print("Network execution passes used: 0")
