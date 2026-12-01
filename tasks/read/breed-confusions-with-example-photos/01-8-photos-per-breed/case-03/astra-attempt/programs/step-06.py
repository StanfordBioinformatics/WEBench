# WHY: Summarize EXECUTE logits with softmax means and bootstrap uncertainty; this neither runs nor fits a network.
import numpy as np
from scipy.special import softmax

names = ["Abyssinian", "Bengal", "Chihuahua", "Egyptian Mau",
         "Japanese Chin", "Maine Coon", "Pomeranian", "Yorkshire Terrier"]
labels = np.load("/work/photo_breed.npy")
parts = []
for k in range(1, 5):
    with np.load(f"/work/pass_{k}.npz") as data:
        print(f"Pass {k} keys:", data.files)
        parts.append(data["source__outputs"])
logits = np.concatenate(parts).astype(np.float64)
probs = softmax(logits, axis=1)
np.save("/work/original_logits.npy", logits)
np.save("/work/original_probs.npy", probs)
means = np.stack([probs[labels == j].mean(axis=0) for j in range(8)])
rng = np.random.default_rng(47291)
np.set_printoptions(precision=4, suppress=True)
for j, name in enumerate(names):
    p = probs[labels == j]
    boot = p[rng.integers(0, len(p), size=(50000, len(p)))].mean(axis=1)
    freq = np.bincount(boot.argmax(axis=1), minlength=8) / len(boot)
    top = np.argsort(means[j])[::-1][:2]
    gap = p[:, top[0]] - p[:, top[1]]
    print(f"\n{j}: {name}")
    print("Mean probabilities:", means[j])
    print("Bootstrap winner frequencies:", freq)
    print("Top two:", top, "mean gap:", gap.mean(), "gap SE:", gap.std(ddof=1)/np.sqrt(8))
np.save("/work/original_means.npy", means)
