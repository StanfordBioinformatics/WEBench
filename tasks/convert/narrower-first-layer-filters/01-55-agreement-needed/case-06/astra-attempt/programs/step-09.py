# WHY: FINAL_WEIGHT_AUDIT — write the selected analytic design and verify its
# schema, numerical bounds, DC preservation, and weight-only metric statistics.
import numpy as np
S=np.load("/work/source_weights.npz")
C=np.load("/work/padding_restore.npz")
M=np.load("/work/final_metric.npz")
out={k:np.array(C[k],dtype=np.float64,order="C") for k in ["conv1_w","conv1_b"]}
assert out["conv1_w"].shape==(32,3,3,3)
assert out["conv1_b"].shape==(32,)
assert all(np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in out.values())
np.savez("/work/answer.npz",**out)
w=S["conv1_w"].reshape(32,45)
t=out["conv1_w"].reshape(32,27)
emb=np.zeros_like(w)
emb[:,M["take"]]=t
metric=M["effective_covariance"]
def energy(a):
    return np.einsum("oi,ij,oj->o",a,metric,a)
relative_error=energy(emb-w)/energy(w)
norm_ratio=np.sqrt(energy(emb)/energy(w))
dc_error=np.max(np.abs(out["conv1_w"].sum((2,3))-S["conv1_w"].sum((2,3))))
centering_error=np.max(np.abs(out["conv1_b"]-S["conv1_b"]+(emb-w)@M["mean_direction"]))
print("FINAL_WEIGHT_AUDIT")
print("Saved /work/answer.npz; keys:",sorted(out))
print("Dtypes:",{k:str(a.dtype) for k,a in out.items()})
print("Maximum absolute weight:",np.max(np.abs(out["conv1_w"])))
print("Maximum absolute bias:",np.max(np.abs(out["conv1_b"])))
print("Maximum per-colour DC-sum discrepancy:",dc_error)
print("Maximum inferred centering discrepancy:",centering_error)
print("Mean relative squared kernel-metric error:",relative_error.mean())
print("Metric norm-ratio range:",norm_ratio.min(),norm_ratio.max())
print("Float32 DC-sum discrepancy:",np.max(np.abs(
    out["conv1_w"].astype(np.float32).astype(np.float64).sum((2,3))-
    S["conv1_w"].sum((2,3)))))
print("Network executions: none. Hidden-photo agreement: unmeasured.")
