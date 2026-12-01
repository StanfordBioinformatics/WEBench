# WHY: Descriptively summarize EXECUTE outputs by supplied breed; no fitting or network execution.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=160)
logits = np.concatenate([
    np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1, 5)
])
p = softmax(logits.astype(np.float64), axis=1)
p = p.reshape(8, 8, 8)
means = p.mean(axis=1)
np.save("/work/original_probs.npy", p)
print("Mean softmax probabilities (rows: true breed, columns: output unit):")
print(means)
print("Leading units:", means.argmax(axis=1))
rng = np.random.default_rng(412)
for j in range(8):
    draws = rng.integers(0, 8, size=(20000, 8))
    winners = p[j, draws].mean(axis=1).argmax(axis=1)
    print("\nBreed", j, "bootstrap winner frequencies:",
          np.bincount(winners, minlength=8)/len(winners))
    print("Individual photograph probabilities:\n", p[j])
