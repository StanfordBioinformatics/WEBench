# WHY: Construct the specified repair analytically, using interval bounds over
# the entire Boolean cube. No network is evaluated on an input.
import numpy as np
import math
from functools import reduce
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
sW1 = np.asarray(W["source_W1"])
sb1 = np.asarray(W["source_b1"])
sW2 = np.asarray(W["source_W2"])
sb2 = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
t = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])
assert np.count_nonzero(selector) == 1
k = int(np.argmax(selector))
assert selector[k] == 1
assert np.all(t == np.floor(t))

# Whole-domain interval upper bounds; these are not point evaluations.
u1 = np.maximum(sb1 + np.maximum(sW1, 0).sum(axis=0), 0)
u2 = np.maximum(sb2 + u1 @ np.maximum(sW2, 0), 0)
M = float(2 ** max(0, math.ceil(math.log2(max(1.0, float(u2[k]))))))
assert M >= u2[k]

# Certify that each predicate score belongs to the integer lattice.
assert np.all(2*sW1 == np.rint(2*sW1))
assert np.all(2*sb1 == np.rint(2*sb1))
lattice = np.array([
    reduce(math.gcd, [abs(int(v)) for v in np.rint(
        2*np.r_[sW1[:,j], sb1[j]]
    )]) / 2
    for j in range(14)
])
assert np.all(lattice[:,None]*P == np.rint(lattice[:,None]*P))

A = {}
A["W1"] = sW1.copy()
A["b1"] = sb1.copy()

# Layer 2: ten source features and two threshold ramps per predicate.
A["W2"] = np.zeros((14,18), dtype=np.float64)
A["b2"] = np.zeros(18, dtype=np.float64)
A["W2"][:,:10] = sW2
A["b2"][:10] = sb2
for i in range(4):
    A["W2"][:,10+2*i] = P[:,i]
    A["W2"][:,11+2*i] = P[:,i]
    A["b2"][10+2*i] = 1-t[i]
    A["b2"][11+2*i] = -t[i]

# Layer 3: ten source features and four exact Boolean indicators.
A["W3"] = np.zeros((18,14), dtype=np.float64)
A["b3"] = np.zeros(14, dtype=np.float64)
A["W3"][:10,:10] = np.eye(10)
for i in range(4):
    A["W3"][10+2*i,10+i] = 1
    A["W3"][11+2*i,10+i] = -1

# Layer 4: ten source features and ReLU(m-j), j=0,1,2,3.
A["W4"] = np.zeros((14,14), dtype=np.float64)
A["b4"] = np.zeros(14, dtype=np.float64)
A["W4"][:10,:10] = np.eye(10)
A["W4"][10:,10:] = 1
A["b4"][10:] = -np.arange(4, dtype=np.float64)

# Layer 5: selected feature becomes ReLU(h2[k] - M*odd_parity).
A["W5"] = np.zeros((14,10), dtype=np.float64)
A["b5"] = np.zeros(10, dtype=np.float64)
A["W5"][:10,:10] = np.eye(10)
A["W5"][10:,k] = -M*np.array([1.,-2.,2.,-2.])

# Unchanged source head.
A["W6"] = np.asarray(W["source_head"]).copy()
A["b6"] = np.asarray(W["source_bias"]).copy()
assert all(a.dtype == np.float64 for a in A.values())
np.savez("/work/answer.npz", **A)
np.savez("/work/repair_certificate.npz",
         hidden1_upper=u1, hidden2_upper=u2,
         lattice=lattice, selected=np.array(k), M=np.array(M))

# Prepare a fixed set of probes, without evaluating any network.
rng = np.random.default_rng(731)
probes = np.vstack([
    np.zeros(16),
    np.ones(16),
    np.arange(16) % 2,
    1 - np.arange(16) % 2,
    rng.integers(0, 2, size=(12,16))
]).astype(np.float64)
np.save("/work/probe_inputs.npy", probes)

print("selected feature (zero-based):", k)
print("hidden1 lattice:", lattice)
print("hidden1 interval upper bounds:", u1)
print("hidden2 interval upper bounds:", u2)
print("selected-feature upper bound:", u2[k], "gate constant M:", M)
print("Predicate integrality certified from weights.")
print("Saved /work/answer.npz; parameters:", sum(a.size for a in A.values()))
