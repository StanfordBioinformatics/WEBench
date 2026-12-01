# WHY: Construct the exact two-phase transport algebraically, audit every weight
# block, and prepare bounded numeric inputs for an optional EXECUTE comparison.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)

def pack_kernel(source, taps):
    source = np.asarray(source, dtype=np.float64)
    L, C, O = source.shape
    packed = np.zeros((taps, 2*C, 2*O), dtype=np.float64)
    for p in range(2):
        for lag in range(L):
            q = (p - lag) % 2
            d = (lag + q - p) // 2
            packed[d, q*C:(q+1)*C, p*O:(p+1)*O] = source[lag]

    # Audit all blocks, including those that must be zero.
    max_error = 0.0
    for d in range(taps):
        for p in range(2):
            for q in range(2):
                lag = 2*d + p - q
                expected = source[lag] if 0 <= lag < L else np.zeros((C, O))
                actual = packed[d, q*C:(q+1)*C, p*O:(p+1)*O]
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
                assert np.array_equal(actual, expected)
    return packed, max_error

K1, audit1 = pack_kernel(W["K1"], 9)
K2, audit2 = pack_kernel(W["K2"], 5)
answer = {
    "K1": K1,
    "b1": np.tile(np.asarray(W["b1"], dtype=np.float64), 2),
    "K2": K2,
    "b2": np.tile(np.asarray(W["b2"], dtype=np.float64), 2),
    "head": np.tile(np.asarray(W["head"], dtype=np.float64), (2, 1)) * 0.5,
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
}
assert all(v.dtype == np.float64 for v in answer.values())
assert sum(v.size for v in answer.values()) == 201217
np.savez("/work/answer.npz", **answer)

rng = np.random.default_rng(20260701)
inputs = np.zeros((8, 64, 8), dtype=np.float64)
inputs[1] = 1.0
inputs[2] = -1.0
inputs[3] = np.where(np.arange(64)[:, None] % 2 == 0, 1.0, -1.0)
inputs[4, 0, 0] = 1.0
inputs[4, 63, 7] = -1.0
inputs[5:] = rng.uniform(-1.0, 1.0, (3, 64, 8))
np.save("/work/transport_inputs.npy", inputs)

print("Saved /work/answer.npz")
print("Shapes:", {k: v.shape for k, v in answer.items()})
print("Parameter count:", sum(v.size for v in answer.values()))
print("Weight-block audit maximum errors:", audit1, audit2)
print("Prepared 8 bounded inputs; no network was run in this block.")
