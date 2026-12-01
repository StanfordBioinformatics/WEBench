# WHY: Construct the exact polyphase transport from source weights, audit its
# coefficient placement, and create numeric inputs for an optional EXECUTE test.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)

def pack_kernel(source):
    source = np.asarray(source, dtype=np.float64)
    L, C, D = source.shape
    target = np.zeros(((L + 1) // 2, 2 * C, 2 * D), dtype=np.float64)
    for k in range(target.shape[0]):
        for q in range(2):
            for p in range(2):
                lag = 2 * k + p - q
                if 0 <= lag < L:
                    target[k, q*C:(q+1)*C, p*D:(p+1)*D] = source[lag]

    # Independent source-lag indexing audit; this does not run a network.
    for p in range(2):
        for lag in range(L):
            q = (p - lag) % 2
            k = (lag + q - p) // 2
            assert np.array_equal(
                target[k, q*C:(q+1)*C, p*D:(p+1)*D], source[lag]
            )
    return target

answer = {
    "K1": pack_kernel(W["K1"]),
    "b1": np.tile(np.asarray(W["b1"], dtype=np.float64), 2),
    "K2": pack_kernel(W["K2"]),
    "b2": np.tile(np.asarray(W["b2"], dtype=np.float64), 2),
    "head": np.tile(np.asarray(W["head"], dtype=np.float64), (2, 1)) / 2.0,
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
}
expected = {
    "K1": (9, 16, 256), "b1": (256,),
    "K2": (5, 256, 128), "b2": (128,),
    "head": (128, 1), "offset": (1,),
}
for name, tensor in answer.items():
    assert tensor.shape == expected[name]
    assert tensor.dtype == np.float64
    assert np.isfinite(tensor).all()
assert sum(t.size for t in answer.values()) == 201217
np.savez("/work/answer.npz", **answer)

inputs = np.zeros((8, 64, 8), dtype=np.float64)
inputs[1] = 1.0
inputs[2] = -1.0
inputs[3] = np.where(np.arange(64)[:, None] % 2 == 0, 1.0, -1.0)
inputs[4, 0] = np.linspace(-1.0, 1.0, 8)
inputs[5, 63] = np.linspace(1.0, -1.0, 8)
rng = np.random.default_rng(202602)
inputs[6] = rng.uniform(-1.0, 1.0, (64, 8))
inputs[7] = rng.choice([-1.0, 1.0], size=(64, 8))
np.save("/work/probes.npy", inputs)

print("Coefficient placement audit passed.")
print("Saved /work/answer.npz: 201217 float64 parameters.")
print("Saved 8 bounded numeric test inputs to /work/probes.npy.")
