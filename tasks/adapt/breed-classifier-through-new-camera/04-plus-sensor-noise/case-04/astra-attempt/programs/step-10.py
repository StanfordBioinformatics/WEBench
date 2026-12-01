# WHY: norm_preservation — apply a weight-metric norm constraint to the projected kernels, retaining the inferred affine center.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/metric_refined.npz")
P=np.load("/work/camera_moments.npz")
Q=np.load("/work/operator_diagnostics.npz")
with np.load("/work/answer.npz") as F:
    answer={k:F[k].copy() for k in F.files}
w=D["conv1_w"].reshape(32,45)
v=answer["conv1_w"].reshape(32,45)
target=np.einsum("oi,ij,oj->o",w,Q["Cxx"],w)
current=np.einsum("oi,ij,oj->o",v,Q["Cyy"],v)
factors=np.sqrt(target/current)
v=v*factors[:,None]
answer["conv1_w"]=v.reshape(32,3,3,5).astype(np.float64)
answer["conv1_b"]=(D["conv1_b"]+
    w@np.kron(M["mean"],M["mask"])-
    v@np.kron(P["mean_y"],M["mask"])).astype(np.float64)
np.savez("/work/answer.npz",**answer)
residual=(target-2*np.einsum("oi,ij,oj->o",w,Q["Cxy"],v)
          +np.einsum("oi,ij,oj->o",v,Q["Cyy"],v))
print("Norm-restoring factors:",np.round(factors,4))
print("Final relative squared operator residual:",residual.sum()/target.sum())
print("Maximum metric norm discrepancy:",
      np.max(np.abs(np.einsum("oi,ij,oj->o",v,Q["Cyy"],v)-target)))
print("Array count:",len(answer))
print("All float64, finite, bounded:",
      all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
          for a in answer.values()))
print("Changed arrays:",[k for k in answer if not np.array_equal(answer[k],D[k])])
