# WHY: Analyze only saved EXECUTE outputs, keeping the eight photographs as the sampling units.
import numpy as np
from scipy.special import softmax

orig = np.load("/work/original_probs.npy")
flip = np.load("/work/flip_probs.npy")
pooled = (orig + flip) / 2
rng = np.random.default_rng(2028)
np.set_printoptions(precision=4, suppress=True)

for j, first in [(4, 9), (5, 13)]:
    views = [orig[j], flip[j]]
    print(f"Breed {j}:")
    for t in range(4):
        logits = np.load(f"/work/pass_{first+t}.npz")["source__outputs"]
        p = softmax(logits, axis=1).reshape(2, 8, 8)
        views.extend([p[0], p[1]])
        print(f" shift {t}, both orientations:", p.mean(axis=(0,1)))
    views = np.stack(views)
    pooled[j] = views.mean(axis=0)
    print(" ten-view mean:", pooled[j].mean(axis=0))
    draws = rng.integers(0, 8, size=(50000, 8))
    winners = pooled[j][draws].mean(axis=1).argmax(axis=1)
    print(" photo-level bootstrap winners:",
          np.bincount(winners, minlength=8) / len(winners))
    leaders = np.argsort(pooled[j].mean(axis=0))[-3:][::-1]
    print(" top units:", leaders)
    print(" per-photo probabilities for top units:\n", pooled[j][:, leaders])

np.save("/work/robustness_probs.npy", pooled)
print("Original leaders:", orig.mean(axis=1).argmax(axis=1))
print("Robustness leaders:", pooled.mean(axis=1).argmax(axis=1))
