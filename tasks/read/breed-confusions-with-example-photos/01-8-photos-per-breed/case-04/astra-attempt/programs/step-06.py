# WHY: Summarize EXECUTE logits statistically and prepare predetermined input transformations.
import numpy as np
from scipy.special import softmax

logits = np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1, 5)
])
probs = softmax(logits.astype(np.float64), axis=1)
labels = np.load("/work/photo_labels.npy")
means = np.stack([probs[labels == j].mean(0) for j in range(8)])
np.save("/work/base_probs.npy", probs)
np.save("/work/base_means.npy", means)
np.set_printoptions(precision=4, suppress=True)
print("Original-photo mean softmax:")
print(means)
print("Winners:", means.argmax(1).tolist())
rng = np.random.default_rng(1024)
for j in range(8):
    pj = probs[labels == j]
    resampled = pj[rng.integers(0, 8, (20000, 8))].mean(1)
    freq = np.bincount(resampled.argmax(1), minlength=8) / 20000
    order = np.argsort(means[j])[::-1]
    print(j, "top units:", order[:3].tolist(),
          "margin:", round(float(means[j, order[0]]-means[j, order[1]]), 4),
          "bootstrap winner frequencies:", freq)

photos = np.asarray(W["photos"], dtype=np.float32)
specs = [
    ("flip", True, 0, 0),
    ("up", False, -4, 0), ("down", False, 4, 0),
    ("left", False, 0, -4), ("right", False, 0, 4),
    ("flip_up", True, -4, 0), ("flip_down", True, 4, 0),
    ("flip_left", True, 0, -4), ("flip_right", True, 0, 4)
]
for name, flip, dy, dx in specs:
    x = photos[:, :, :, ::-1] if flip else photos
    padded = np.pad(x, ((0,0),(0,0),(4,4),(4,4)), mode="edge")
    transformed = padded[:, :, 4-dy:68-dy, 4-dx:68-dx].copy()
    for b in range(4):
        np.save(f"/work/{name}_{b}.npy", transformed[16*b:16*(b+1)])
print("Prepared fixed flip and edge-padded translation views.")
