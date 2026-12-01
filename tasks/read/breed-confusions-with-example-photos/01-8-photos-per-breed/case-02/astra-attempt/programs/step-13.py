# WHY: Summarize the fixed flip experiment and its photograph-level variability, without fitting.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=160)
original = np.load("/work/original_probs.npy")
flipped = softmax(np.concatenate([
    np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(5, 9)
]).astype(np.float64), axis=1).reshape(8, 8, 8)
paired = (original + flipped) / 2
np.save("/work/flipped_probs.npy", flipped)
np.save("/work/paired_probs.npy", paired)
print("Flipped means:\n", flipped.mean(axis=1))
print("Original/flip paired means:\n", paired.mean(axis=1))
rng = np.random.default_rng(413)
for j in range(8):
    means = paired[j, rng.integers(0, 8, size=(20000, 8))].mean(axis=1)
    print("Breed", j, "paired-photo bootstrap winner frequencies:",
          np.bincount(means.argmax(axis=1), minlength=8)/len(means))
