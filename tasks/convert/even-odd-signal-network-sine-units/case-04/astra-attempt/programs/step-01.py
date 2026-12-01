# WHY: Construct the exact two-phase transport analytically, without running
# either network, and create bounded numeric inputs for optional EXECUTE checks.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)

def pack_kernel(kernel, target_taps):
    kernel = np.asarray(kernel, dtype=np.float64)
    taps, cin, cout = kernel.shape
    packed = np.zeros((target_taps, 2 * cin, 2 * cout), dtype=np.float64)
    for q in range(2):
        for lag in range(taps):
            p = (q - lag) % 2
            delay = (lag + p - q) // 2
            assert 0 <= delay < target_taps
            packed[delay, p*cin:(p+1)*cin, q*cout:(q+1)*cout] = kernel[lag]
    return packed

target = {
    "K1": pack_kernel(W["K1"], 9),
    "b1": np.tile(np.asarray(W["b1"], dtype=np.float64), 2),
    "K2": pack_kernel(W["K2"], 5),
    "b2": np.tile(np.asarray(W["b2"], dtype=np.float64), 2),
    "head": np.tile(np.asarray(W["head"], dtype=np.float64), (2, 1)) * 0.5,
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
    "g2": np.tile(np.asarray(W["g2"], dtype=np.float64), 2),
}
expected_shapes = {
    "K1": (9, 16, 256), "b1": (256,),
    "K2": (5, 256, 128), "b2": (128,),
    "head": (128, 1), "offset": (1,), "g2": (128,),
}
for name, value in target.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("Total parameters:", sum(value.size for value in target.values()))

rng = np.random.default_rng(2026)
probes = rng.uniform(-1.0, 1.0, size=(8, 64, 8))
probes[0] = 0.0
probes[1] = 1.0
probes[2] = -1.0
probes[3] = np.where(np.arange(64)[:, None] % 2 == 0, 1.0, -1.0)
probes[4] = 0.0
probes[4, 0] = np.linspace(-1.0, 1.0, 8)
probes[4, 63] = np.linspace(1.0, -1.0, 8)
np.save("/work/probes.npy", probes)
print("Saved eight bounded verification signals to /work/probes.npy")
