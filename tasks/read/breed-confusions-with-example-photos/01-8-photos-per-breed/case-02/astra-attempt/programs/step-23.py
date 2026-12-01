# WHY: Analyze the predeclared sensitivity measurements; all probabilities derive from EXECUTE logits.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=160)
original = np.load("/work/original_probs.npy")[[0, 2]]
flipped = np.load("/work/flipped_probs.npy")[[0, 2]]
shifted = np.stack([
    softmax(np.load(f"/work/pass_{k}.npz")["source__outputs"].astype(np.float64), axis=1).reshape(2,8,8)
    for k in range(9, 17)
])
views = np.concatenate([original[None], flipped[None], shifted], axis=0)
paired = views.mean(axis=0)
np.save("/work/sensitivity_probs.npy", views)
np.save("/work/sensitivity_photo_means.npy", paired)
for i, j in enumerate([0, 2]):
    print("\nBreed", j)
    print("Mean probabilities for each of 10 views:\n", views[:,i].mean(axis=1))
    print("Overall view mean:", paired[i].mean(axis=0))
    print("Photograph-level view means:\n", paired[i])
    rng = np.random.default_rng(414+j)
    boot = paired[i, rng.integers(0,8,size=(50000,8))].mean(axis=1)
    print("Photograph bootstrap winner frequencies:",
          np.bincount(boot.argmax(axis=1), minlength=8)/len(boot))
