# WHY: Write weights from the certified algebraic conversion, and prepare
# evaluation inputs without evaluating any network.
import numpy as np
from itertools import product
from scipy.optimize import linprog

S = np.load("/work/source_arrays.npz")
W1, bs1 = S["src_W1"], S["src_b1"]
W2, bs2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]
eps = 2.0**-44

A1 = np.zeros((6, 3), dtype=np.float64)
b1 = np.zeros(6, dtype=np.float64)
A1[:3] = eps*np.eye(3)

# xhat = softsign(eps*x)/eps remains within the supplied box.
# Channels 0:13 yield |W1*xhat+bs1|/128.
# Channels 13:16 yield (xhat+4)/16.
A2 = np.zeros((18, 6), dtype=np.float64)
b2 = np.zeros(18, dtype=np.float64)
A2[:13, :3] = W1/(128*eps)
b2[:13] = bs1/128
A2[13:16, :3] = np.eye(3)/(16*eps)
b2[13:16] = 0.25

# ReLU(W1*xhat+bs1) = H*g2 + hconstant.
H = np.zeros((13, 18), dtype=np.float64)
H[np.arange(13), np.arange(13)] = 64
H[:, 13:16] = 8*W1
hconstant = 0.5*bs1 - 2*W1.sum(axis=1)
Q = W2 @ H
qconstant = W2 @ hconstant + bs2

R = np.zeros((3, 7), dtype=np.float64)
P = np.zeros((3, 7), dtype=np.float64)
R[0, 2] = -2
R[1, 2], R[1, 4] = -2, 0.25
R[2, 2], R[2, 5] = 2, -0.5
P[0, 0], P[1, 4], P[2, 3] = 2, -1, 1

rg, rc = R @ Q, R @ qconstant + S["src_c"]
pg, pc = P @ Q, P @ qconstant
V = np.zeros((9, 18), dtype=np.float64)
c = np.zeros(9, dtype=np.float64)
for j in range(3):
    V[3*j+1], c[3*j+1] = pg[j], pc[j]
    V[3*j+2], c[3*j+2] = -3*rg[j]-pg[j], -3*rc[j]-pc[j]

answer = dict(A1=A1, b1=b1, A2=A2, b2=b2, V=V, c=c)
for name, arr in answer.items():
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e15
    print(name, arr.shape, "maximum absolute entry:", np.max(np.abs(arr)))
np.savez("/work/answer.npz", **answer)

corners = np.array(list(product(*zip(lo, hi))), dtype=np.float64)
np.save("/work/corners.npy", corners)
rng = np.random.default_rng(20260307)
np.save("/work/random_probes.npy", rng.uniform(lo, hi, size=(8, 3)))

# Feasibility LPs return witnesses on first-layer affine zero planes.
witnesses, units = [], []
for i in range(13):
    result = linprog(np.zeros(3), A_eq=W1[i:i+1],
                     b_eq=-bs1[i:i+1], bounds=list(zip(lo, hi)),
                     method="highs")
    if result.success:
        witnesses.append(result.x)
        units.append(i)
witnesses = np.array(witnesses, dtype=np.float64)
np.save("/work/zero_probes_1.npy", witnesses[:8])
np.save("/work/zero_probes_2.npy", witnesses[8:])
print("First-layer zero-plane witness units:", units)
print("Saved answer and four probe batches.")
