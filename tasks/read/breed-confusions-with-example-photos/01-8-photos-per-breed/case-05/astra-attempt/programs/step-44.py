# WHY: Compare fixed-view summaries and photo-level uncertainty using only returned logits.
import numpy as np
from scipy.special import softmax

views = [np.load("/work/original_probabilities.npy"),
         np.load("/work/flip_probabilities.npy")]
for v in range(8):
    logits = np.concatenate([
        np.load(f"/work/pass_{9+4*v+k}.npz")["source__outputs"]
        for k in range(4)
    ])
    views.append(softmax(logits.astype(np.float64), axis=1).reshape(8, 8, 8))
views = np.stack(views)  # view, breed, photo, unit
np.save("/work/ten_view_probabilities.npy", views)
photo_means = views.mean(axis=0)
rng = np.random.default_rng(430)
indices = rng.integers(0, 8, size=(50000, 8))
np.set_printoptions(precision=5, suppress=True)
for j in range(8):
    print("\nBreed", j)
    print("original mean:", views[0, j].mean(axis=0))
    print("ten-view mean:", photo_means[j].mean(axis=0))
    print("view winners:", views[:, j].mean(axis=1).argmax(axis=1))
    print("photo-level resampling:", np.bincount(
        photo_means[j][indices].mean(axis=1).argmax(axis=1), minlength=8
    ) / len(indices))
    if j in (1, 5, 7):
        print("per-view means:\n", views[:, j].mean(axis=1))
        print("per-photo view means:\n", photo_means[j])
print("\nCombined leaders:", photo_means.mean(axis=1).argmax(axis=1).tolist())
