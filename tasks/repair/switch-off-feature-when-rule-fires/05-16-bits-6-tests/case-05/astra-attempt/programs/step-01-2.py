# WHY: Inspect weights and derive Boolean-domain interval bounds for gating the selected feature.
import numpy as np

print("Available arrays:", sorted(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max:", float(a.min()), float(a.max()))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])

A, a = np.asarray(W["source_W1"]), np.asarray(W["source_b1"])
B, b = np.asarray(W["source_W2"]), np.asarray(W["source_b2"])
lo1 = np.maximum(a + np.minimum(A, 0).sum(axis=0), 0)
hi1 = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
lo2 = np.maximum(b + lo1 @ np.maximum(B, 0) + hi1 @ np.minimum(B, 0), 0)
hi2 = np.maximum(b + hi1 @ np.maximum(B, 0) + lo1 @ np.minimum(B, 0), 0)
P = np.asarray(W["predicate_weights"])
plo = lo1 @ np.maximum(P, 0) + hi1 @ np.minimum(P, 0)
phi = hi1 @ np.maximum(P, 0) + lo1 @ np.minimum(P, 0)
j = int(np.argmax(W["selector"]))
print("hidden1 upper bounds:", hi1)
print("predicate score intervals:", np.column_stack([plo, phi]))
print("selected hidden2 index and interval:", j, (lo2[j], hi2[j]))
print("head:", W["source_head"])
np.savez("/work/domain_bounds.npz", lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2, plo=plo, phi=phi)
