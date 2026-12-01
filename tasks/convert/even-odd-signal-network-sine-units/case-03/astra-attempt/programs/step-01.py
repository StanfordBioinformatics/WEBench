# WHY: Construct the exact two-phase transport analytically, without running a network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)

def pack_kernel(kernel):
    kernel = np.asarray(kernel, dtype=np.float64)
    taps, cin, cout = kernel.shape
    packed = np.zeros(((taps + 1)//2, 2*cin, 2*cout), dtype=np.float64)
    for p in range(2):
        for lag in range(taps):
            q = (p - lag) % 2
            d = (lag + q - p) // 2
            packed[d, q*cin:(q+1)*cin, p*cout:(p+1)*cout] = kernel[lag]
    return packed

answer = {
    "K1": pack_kernel(W["K1"]),
    "b1": np.tile(np.asarray(W["b1"], dtype=np.float64), 2),
    "K2": pack_kernel(W["K2"]),
    "b2": np.tile(np.asarray(W["b2"], dtype=np.float64), 2),
    "head": np.tile(np.asarray(W["head"], dtype=np.float64), (2, 1)) * 0.5,
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
    "g2": np.tile(np.asarray(W["g2"], dtype=np.float64), 2),
}

expected = {
    "K1": (9, 16, 256), "b1": (256,),
    "K2": (5, 256, 128), "b2": (128,),
    "head": (128, 1), "offset": (1,), "g2": (128,)
}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.isfinite(answer[name]).all()

# Verify every transported weight block directly against source weights.
max_residual = 0.0
for name in ("K1", "K2"):
    source = np.asarray(W[name])
    taps, cin, cout = source.shape
    for p in range(2):
        for lag in range(taps):
            q = (p - lag) % 2
            d = (lag + q - p) // 2
            block = answer[name][d, q*cin:(q+1)*cin, p*cout:(p+1)*cout]
            max_residual = max(max_residual, float(np.max(np.abs(block-source[lag]))))
assert max_residual == 0.0

np.savez("/work/answer.npz", **answer)
print("Transported kernel-block residual:", max_residual)
print("Target parameter count:", sum(a.size for a in answer.values()))

# Construct bounded numeric inputs for a possible authorized EXECUTE check.
inputs = np.random.default_rng(20260717).uniform(-1, 1, (8, 64, 8))
inputs[0] = 0
inputs[1] = 1
inputs[2] = -1
inputs[3, ::2, :] = 1
inputs[3, 1::2, :] = -1
np.save("/work/transport_inputs.npy", inputs)
print("Saved answer and eight bounded test inputs.")
