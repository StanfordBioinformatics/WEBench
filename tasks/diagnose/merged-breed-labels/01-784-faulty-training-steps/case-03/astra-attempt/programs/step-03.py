# WHY: Examine weight-only head geometry, distinguishing broad output suppression from ordinary breed similarity.
import numpy as np
P = np.asarray(W["fc1_w"])
q = np.asarray(W["fc1_b"])
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
metrics = {
    "uniform": np.ones(128),
    "fc1_row_norm": np.linalg.norm(P,axis=1),
    "fc1_positive_sum": np.maximum(P,0).sum(axis=1),
    "fc1_positive_rowsum": np.maximum(P.sum(axis=1),0),
    "fc1_positive_bias": np.maximum(q,0),
}
print("Weighted output-row means (weights derived only from head parameters):")
print("unit", *metrics)
for j in range(12):
    print(j, *[round(float(V[j] @ v / v.sum()),6) for v in metrics.values()])
dead = np.all(P <= 0,axis=1) & (q <= 0)
print("Provably dead fc1 units for nonnegative pooled features:", np.flatnonzero(dead))
idx = np.argsort(np.linalg.norm(P,axis=1))[::-1][:32]
print("Highest-norm fc1 rows: unit, norm, row sum, bias, then 12 output weights")
for k in idx:
    print(int(k), round(float(np.linalg.norm(P[k])),3), round(float(P[k].sum()),3),
          round(float(q[k]),3), np.round(V[:,k],3).tolist())
T = V @ P
print("Linear weight-product statistics (not network evaluations):")
for j in range(12):
    print(j, "mean", round(float(T[j].mean()),5),
          "norm", round(float(np.linalg.norm(T[j])),5),
          "positive_fraction", round(float(np.mean(T[j]>0)),5))
