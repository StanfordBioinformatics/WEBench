# WHY: Summarize EXECUTE outputs and prepare label-preserving flips; no network is run here.
import numpy as np
from scipy.special import softmax

names = ["Birman", "Chihuahua", "Japanese Chin", "Persian",
         "Pomeranian", "Ragdoll", "Siamese", "Yorkshire Terrier"]
logits = np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"]
                         for k in range(1, 5)], axis=0)
p = softmax(logits, axis=1).reshape(8, 8, 8)
np.save("/work/original_probs.npy", p)
rng = np.random.default_rng(2026)
np.set_printoptions(precision=4, suppress=True)
for j, name in enumerate(names):
    means = p[j].mean(axis=0)
    draws = rng.integers(0, 8, size=(20000, 8))
    winners = p[j][draws].mean(axis=1).argmax(axis=1)
    rates = np.bincount(winners, minlength=8) / len(winners)
    print(f"{j}: {name}")
    print(" mean probabilities:", means)
    print(" bootstrap winners: ", rates)
    print(" per-photo winners: ", p[j].argmax(axis=1))
    top = np.argsort(means)[-2:][::-1]
    print(" top-two per-photo probabilities:\n", p[j][:, top])

photos = np.asarray(W["photos"])
for b in range(4):
    np.save(f"/work/flipped_{b}.npy", photos[16*b:16*(b+1), :, :, ::-1].copy())
