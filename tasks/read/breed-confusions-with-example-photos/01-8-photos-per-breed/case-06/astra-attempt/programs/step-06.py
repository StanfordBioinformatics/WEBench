# WHY: Summarize EXECUTE outputs directly by breed, without fitting any model or weights.
import numpy as np
from scipy.special import softmax
logits = np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,5)])
p = softmax(logits.astype(np.float64), axis=1)
labels = np.load("/work/photo_breed.npy")
np.save("/work/base_logits.npy", logits)
np.save("/work/base_probs.npy", p)
rng = np.random.default_rng(49281)
np.set_printoptions(precision=4, suppress=True)
for j in range(8):
    pj = p[labels == j]
    mean = pj.mean(axis=0)
    boot = pj[rng.integers(0,8,size=(20000,8))].mean(axis=1)
    winners = np.bincount(boot.argmax(axis=1), minlength=8)/len(boot)
    print(f"\nBreed {j}: mean {mean}; bootstrap winner shares {winners}")
    print("Per-photo probabilities:", pj)
np.save("/work/base_means.npy", np.stack([p[labels==j].mean(axis=0) for j in range(8)]))
