# WHY: Compare measured original, flip, shift, and crop outputs, with uncertainty resampled at the photograph level.
import json
import numpy as np
from scipy.special import softmax

labels = np.load("/work/photo_breed.npy")
indices = np.load("/work/diagnostic_indices.npy")
original = np.load("/work/original_probs.npy")
flipped = np.load("/work/flipped_probs.npy")
with open("/work/diagnostic_manifest.json") as f:
    manifest = json.load(f)
views = []
for v in range(12):
    logits = np.concatenate([
        np.load(f"/work/pass_{9+2*v+b}.npz")["source__outputs"] for b in range(2)
    ]).astype(np.float64)
    views.append(softmax(logits, axis=1))
views = np.stack(views)
np.save("/work/diagnostic_probs.npy", views)
nonresized = np.concatenate([original[indices][None], flipped[indices][None], views[:8]], axis=0)
photo_averages = nonresized.mean(axis=0)
np.save("/work/nonresized_photo_averages.npy", photo_averages)

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(364918)
for j in [0, 2, 3, 5]:
    mask = labels[indices] == j
    print("\nBREED", j)
    print("Original:", original[labels == j].mean(axis=0))
    print("Flip:", flipped[labels == j].mean(axis=0))
    print("Shifts, including flipped:", views[:8, mask].mean(axis=(0, 1)))
    print("56x56 crop:", views[8:10, mask].mean(axis=(0, 1)))
    print("48x48 crop:", views[10:12, mask].mean(axis=(0, 1)))
    p = photo_averages[mask]
    print("Nonresized-view mean:", p.mean(axis=0))
    samples = p[rng.integers(0, 8, size=(50000, 8))].mean(axis=1)
    print("Photo-level bootstrap winner frequencies:",
          np.bincount(samples.argmax(axis=1), minlength=8) / len(samples))
    print("Nonresized per-photo probabilities:\n", p)
