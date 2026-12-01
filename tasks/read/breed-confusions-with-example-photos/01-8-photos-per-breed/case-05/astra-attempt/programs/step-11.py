# WHY: Summarize flip robustness and prepare predetermined ±3-pixel translations, without fitting.
import numpy as np
from scipy.special import softmax

original = np.load("/work/original_probabilities.npy")
flipped = np.concatenate([
    np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(5, 9)
])
flipped = softmax(flipped.astype(np.float64), axis=1).reshape(8, 8, 8)
np.save("/work/flip_probabilities.npy", flipped)
paired = (original + flipped) / 2
rng = np.random.default_rng(429)
indices = rng.integers(0, 8, size=(20000, 8))
np.set_printoptions(precision=4, suppress=True)
for j in range(8):
    print(j, "flip mean:", flipped[j].mean(axis=0))
    print("paired mean:", paired[j].mean(axis=0))
    print("paired resampling:", np.bincount(
        paired[j][indices].mean(axis=1).argmax(axis=1), minlength=8
    ) / len(indices))

photos = np.asarray(W["photos"], dtype=np.float32)
specs = [(dy, dx, flip) for flip in (False, True)
         for dy, dx in [(-3, 0), (3, 0), (0, -3), (0, 3)]]
for v, (dy, dx, flip) in enumerate(specs):
    base = photos[:, :, :, ::-1] if flip else photos
    padded = np.pad(base, ((0, 0), (0, 0), (3, 3), (3, 3)), mode="reflect")
    shifted = padded[:, :, 3-dy:67-dy, 3-dx:67-dx].copy()
    for k in range(4):
        np.save(f"/work/shift_{v}_{k}.npy", shifted[16*k:16*(k+1)])
print("Fixed shift views:", list(enumerate(specs)))
