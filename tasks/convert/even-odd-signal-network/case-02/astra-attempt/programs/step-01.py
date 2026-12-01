# WHY: Construction A analytically transports every source weight into the two-phase network; no network is evaluated.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)

def pack_kernel(source):
    source = np.asarray(source, dtype=np.float64)
    L, cin, cout = source.shape
    packed = np.zeros(((L + 1) // 2, 2 * cin, 2 * cout), dtype=np.float64)
    for p in range(2):
        for lag in range(L):
            q = (p - lag) % 2
            d = (lag + q - p) // 2
            packed[d, q*cin:(q+1)*cin, p*cout:(p+1)*cout] = source[lag]
    # Check every transported weight block against its source.
    for p in range(2):
        for lag in range(L):
            q = (p - lag) % 2
            d = (lag + q - p) // 2
            assert np.array_equal(
                packed[d, q*cin:(q+1)*cin, p*cout:(p+1)*cout],
                source[lag]
            )
    return packed

answer = {
    "K1": pack_kernel(W["K1"]),
    "b1": np.tile(np.asarray(W["b1"], dtype=np.float64), 2),
    "K2": pack_kernel(W["K2"]),
    "b2": np.tile(np.asarray(W["b2"], dtype=np.float64), 2),
    "head": np.tile(np.asarray(W["head"], dtype=np.float64) / 2.0, (2, 1)),
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
}
expected = {
    "K1": (9, 16, 256), "b1": (256,),
    "K2": (5, 256, 128), "b2": (128,),
    "head": (128, 1), "offset": (1,),
}
for name, value in answer.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
assert sum(value.size for value in answer.values()) == 201217
np.savez("/work/answer.npz", **answer)

# Construct bounded numeric signals solely for a subsequent EXECUTE check.
rng = np.random.default_rng(173)
inputs = np.empty((8, 64, 8), dtype=np.float64)
inputs[0] = 0.0
inputs[1] = 1.0
inputs[2] = -1.0
inputs[3] = np.where(np.arange(64)[:, None] % 2 == 0, 1.0, -1.0)
inputs[4:7] = rng.uniform(-1.0, 1.0, size=(3, 64, 8))
inputs[7] = rng.choice(np.array([-1.0, 1.0]), size=(64, 8))
np.save("/work/transport_inputs.npy", inputs)

print("Construction A: every routed kernel block matches its source.")
print("Saved /work/answer.npz:", {k: v.shape for k, v in answer.items()})
print("Parameters:", sum(v.size for v in answer.values()))
print("Saved 8 bounded test inputs for EXECUTE.")
