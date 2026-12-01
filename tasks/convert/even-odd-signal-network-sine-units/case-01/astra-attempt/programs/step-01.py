# WHY: Apply the exact polyphase weight transformation, verify its indexing,
# and construct bounded numeric inputs for optional EXECUTE-only validation.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)

def pack_kernel(source):
    source = np.asarray(source, dtype=np.float64)
    taps, cin, cout = source.shape
    assert taps % 2 == 1
    target = np.zeros(((taps + 1)//2, 2*cin, 2*cout), dtype=np.float64)
    occupied = set()
    for p in range(2):
        for lag in range(taps):
            r = (p - lag) % 2
            d = (lag + r - p) // 2
            assert 2*d + p - r == lag
            assert (d, r, p) not in occupied
            occupied.add((d, r, p))
            target[d, r*cin:(r+1)*cin, p*cout:(p+1)*cout] = source[lag]
    for p in range(2):
        for lag in range(taps):
            r = (p - lag) % 2
            d = (lag + r - p) // 2
            assert np.array_equal(
                target[d, r*cin:(r+1)*cin, p*cout:(p+1)*cout],
                source[lag]
            )
    for d in range(target.shape[0]):
        for r in range(2):
            for p in range(2):
                if (d, r, p) not in occupied:
                    assert not np.any(target[d, r*cin:(r+1)*cin, p*cout:(p+1)*cout])
    return target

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
    "head": (128, 1), "offset": (1,), "g2": (128,),
}
assert set(answer) == set(expected)
for key, shape in expected.items():
    assert answer[key].shape == shape
    assert answer[key].dtype == np.float64
    assert np.all(np.isfinite(answer[key]))
assert sum(a.size for a in answer.values()) == 201345
np.savez("/work/answer.npz", **answer)
print("Weight-transport assertions passed; saved 201345 float64 parameters.")

inputs = np.zeros((8, 64, 8), dtype=np.float64)
inputs[1] = 1.0
inputs[2] = -1.0
inputs[3] = np.where(np.arange(64) % 2 == 0, 1.0, -1.0)[:, None]
inputs[4] = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)[None, :]
inputs[5, 63] = np.linspace(-1.0, 1.0, 8)
inputs[6:] = np.random.default_rng(0).uniform(-1.0, 1.0, (2, 64, 8))
np.save("/work/validation_inputs.npy", inputs)
print("Saved eight bounded validation inputs; no network was run in this block.")
