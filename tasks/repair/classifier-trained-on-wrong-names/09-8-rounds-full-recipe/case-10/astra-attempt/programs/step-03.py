# WHY: Construct the stated analytic repair and encode it as rank-limited head edits.
import os
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"])
targets = np.flatnonzero(M.sum(axis=0) > 1)
sources = np.setdiff1d(np.arange(12), targets)
groups = [np.union1d(np.flatnonzero(M[:, t]), [t]) for t in targets]
assert sorted(np.concatenate(groups).tolist()) == list(range(12))
assert all(len(g) == 4 for g in groups)

# fc1: remove half the row-constant component; leave biases unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# fc2: remove the shared mislabelled-row component, then the common logit gauge.
R = B.copy()
R[sources] -= B[sources].mean(axis=0)
R -= R.mean(axis=0, keepdims=True)

# Attenuate within-group contrasts along the ORIGINAL target-row span.
Q, _ = np.linalg.qr(B[targets].T, mode="reduced")
repaired_B = R.copy()
for group in groups:
    contrast = R[group] - R[group].mean(axis=0, keepdims=True)
    repaired_B[group] -= 0.5 * (contrast @ Q) @ Q.T

# Center biases separately for the nine relabelled and three target breeds.
repaired_b = b.copy()
repaired_b[sources] -= b[sources].mean()
repaired_b[targets] -= b[targets].mean()

delta2 = np.column_stack((repaired_B - B, repaired_b - b))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", U1=U1, V1=V1, U2=U2, V2=V2)

delta1 = U1 @ V1.T
print("Groups:", [g.tolist() for g in groups])
print("Edit ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("fc1 bias edit norm:", np.linalg.norm(delta1[:, -1]))
print("fc2 factor reconstruction error:", np.max(np.abs(U2 @ V2.T - delta2)))
print("Submitted numbers:", sum(x.size for x in [U1, V1, U2, V2]))
print("All finite:", all(np.isfinite(x).all() for x in [U1, V1, U2, V2]))
