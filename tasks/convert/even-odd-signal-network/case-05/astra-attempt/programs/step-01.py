# WHY: Construct the exact two-phase transport from weights only; prepare numeric inputs for EXECUTE.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
src = {name: np.asarray(W[name], dtype=np.float64)
       for name in ("K1", "b1", "K2", "b2", "head", "offset")}

def pack_kernel(K):
    taps, cin, cout = K.shape
    P = np.zeros(((taps + 1)//2, 2*cin, 2*cout), dtype=np.float64)
    for lag in range(taps):
        for p in range(2):
            q = (p - lag) % 2
            d = (lag + q - p) // 2
            P[d, q*cin:(q+1)*cin, p*cout:(p+1)*cout] = K[lag]
    return P

target = {
    "K1": pack_kernel(src["K1"]),
    "b1": np.tile(src["b1"], 2),
    "K2": pack_kernel(src["K2"]),
    "b2": np.tile(src["b2"], 2),
    "head": np.concatenate((src["head"], src["head"]), axis=0) / 2.0,
    "offset": src["offset"].copy(),
}

# Independently check every packed kernel block, including structural zeros.
max_weight_error = 0.0
for name in ("K1", "K2"):
    K, P = src[name], target[name]
    taps, cin, cout = K.shape
    for d in range(P.shape[0]):
        for q in range(2):
            for p in range(2):
                lag = 2*d + p - q
                expected = K[lag] if 0 <= lag < taps else np.zeros((cin, cout))
                actual = P[d, q*cin:(q+1)*cin, p*cout:(p+1)*cout]
                max_weight_error = max(
                    max_weight_error, float(np.max(np.abs(actual - expected)))
                )
assert max_weight_error == 0.0

expected_shapes = {
    "K1": (9, 16, 256), "b1": (256,),
    "K2": (5, 256, 128), "b2": (128,),
    "head": (128, 1), "offset": (1,)
}
for name, value in target.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
assert sum(v.size for v in target.values()) == 201217

np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("Maximum kernel transport identity error:", max_weight_error)
print("Parameter count:", sum(v.size for v in target.values()))

rng = np.random.default_rng(4017)
inputs = np.zeros((8, 64, 8), dtype=np.float64)
inputs[1] = 1.0
inputs[2] = -1.0
inputs[3, ::2, :] = 1.0
inputs[3, 1::2, :] = -1.0
inputs[4, 63, 7] = 1.0
inputs[5:] = rng.uniform(-1.0, 1.0, size=(3, 64, 8))
np.save("/work/transport_inputs.npy", inputs)
print("Prepared eight bounded numeric inputs for EXECUTE.")
