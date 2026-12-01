# WHY: Write the analytically projected first layer and validate its weight-space invariants.
import json
import numpy as np
s=np.load("/work/source_weights.npz")
p=np.load("/work/projection_padding_averaged.npz")
u=p["u"]
target_opponent=p["corrected"].reshape(32,3,3,3)
target=np.einsum("kc,okij->ocij",u,target_opponent).astype(np.float64)
bias=s["conv1_b"].astype(np.float64).copy()
assert target.shape==(32,3,3,3)
assert bias.shape==(32,)
assert np.isfinite(target).all() and np.isfinite(bias).all()
assert max(np.max(np.abs(target)),np.max(np.abs(bias)))<=1e6
np.savez("/work/answer.npz",conv1_w=target,conv1_b=bias)

v=p["original"]
z=p["corrected"]
Q,H,R=p["Q"],p["H"],p["R"]
source_energy=np.einsum("oi,ij,oj->o",v,Q,v)
target_energy=np.einsum("oi,ij,oj->o",z,H,z)
error_energy=source_energy+target_energy-2*np.einsum("oi,ij,oj->o",z,R,v)
print("Saved /work/answer.npz")
print("dtypes:",target.dtype,bias.dtype)
print("max weight magnitude:",np.max(np.abs(target)))
print("bias unchanged:",np.array_equal(bias,s["conv1_b"]))
print("max color-sum discrepancy:",
      np.max(np.abs(target.sum(axis=(2,3))-s["conv1_w"].sum(axis=(2,3)))))
print("max relative metric-energy discrepancy:",
      np.max(np.abs(target_energy/source_energy-1)))
print("mean relative squared metric error:",np.mean(error_energy/source_energy))
print("float32 color-sum discrepancy:",
      np.max(np.abs(target.astype(np.float32).astype(np.float64).sum(axis=(2,3))
                    -s["conv1_w"].sum(axis=(2,3)))))
print("No network inference or prediction tests were run.")
design={
    "method":"Padding-aware spectral quadratic projection, exact per-color sums, per-filter metric-norm restoration",
    "spectral_alpha":float(p["params"][0]),
    "spectral_blur":float(p["params"][1]),
    "metric_amplitudes":p["params"][2:].tolist(),
    "bias":"unchanged",
    "data_used":"supplied weights only",
    "prediction_agreement":"not measured"
}
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
