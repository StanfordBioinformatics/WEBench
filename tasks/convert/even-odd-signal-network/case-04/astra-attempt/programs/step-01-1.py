# WHY: Analytically pack both convolution layers, verify coefficient identities,
# and construct numeric test signals without evaluating any network.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)

def pack_kernel(K):
    L, C, O = K.shape
    assert L % 2 == 1
    P = np.zeros(((L + 1) // 2, 2*C, 2*O), dtype=np.float64)
    for d in range(P.shape[0]):
        for q in range(2):
            for p in range(2):
                lag = 2*d + p - q
                if 0 <= lag < L:
                    P[d, q*C:(q+1)*C, p*O:(p+1)*O] = K[lag]
    return P

target = {
    "K1": pack_kernel(W["K1"]),
    "b1": np.tile(W["b1"], 2).astype(np.float64),
    "K2": pack_kernel(W["K2"]),
    "b2": np.tile(W["b2"], 2).astype(np.float64),
    "head": np.tile(W["head"], (2, 1)).astype(np.float64) * 0.5,
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
}

# Independently verify the mapping from each source lag and output phase.
for name in ("K1", "K2"):
    K, P = W[name], target[name]
    L, C, O = K.shape
    expected_nonzero_blocks = set()
    max_error = 0.0
    for p in range(2):
        for lag in range(L):
            q = (p - lag) % 2
            d = (lag + q - p) // 2
            block = P[d, q*C:(q+1)*C, p*O:(p+1)*O]
            max_error = max(max_error, float(np.max(np.abs(block - K[lag]))))
            expected_nonzero_blocks.add((d, q, p))
    for d in range(P.shape[0]):
        for q in range(2):
            for p in range(2):
                if (d, q, p) not in expected_nonzero_blocks:
                    assert not np.any(P[d, q*C:(q+1)*C, p*O:(p+1)*O])
    assert max_error == 0.0
    print(name, "maximum coefficient-mapping error:", max_error)

for name in ("b1", "b2"):
    for phase in np.split(target[name], 2):
        assert np.array_equal(phase, W[name])
for phase in np.split(target["head"], 2, axis=0):
    assert np.array_equal(2.0 * phase, W["head"])
assert np.array_equal(target["offset"], W["offset"])
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in target.values())
assert sum(a.size for a in target.values()) == 201217
np.savez("/work/answer.npz", **target)
print("Saved:", {k: v.shape for k, v in target.items()})

t = np.arange(64, dtype=np.float64)[:, None]
c = np.arange(8, dtype=np.float64)[None, :]
probes = np.stack([
    np.zeros((64, 8), dtype=np.float64),
    np.ones((64, 8), dtype=np.float64),
    1.0 - 2.0 * ((t + c) % 2),
    np.sin(2.0*np.pi*t*(c + 1.0)/64.0 + c/3.0),
])
assert probes.shape == (4, 64, 8)
assert np.max(np.abs(probes)) <= 1.0
np.save("/work/probes.npy", probes)
print("Saved four bounded numeric probes for EXECUTE.")
