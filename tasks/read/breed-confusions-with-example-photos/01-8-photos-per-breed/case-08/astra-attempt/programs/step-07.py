# WHY: Summarize EXECUTE logits by breed and prepare flipped photographs; no model is fitted or run.
import numpy as np
from scipy.special import softmax
labels = np.load("/work/photo_breed.npy")
outs = []
for k in range(1,5):
    with np.load(f"/work/pass_{k}.npz") as z:
        print("pass", k, "keys", z.files)
        outs.append(z["source__outputs"])
logits = np.concatenate(outs)
p = softmax(logits, axis=1)
means = np.array([p[labels == j].mean(0) for j in range(8)])
np.save("/work/original_probabilities.npy", p)
np.save("/work/original_means.npy", means)
np.set_printoptions(precision=4, suppress=True)
print("Mean softmax rows:\n", means)
print("Winning units:", means.argmax(1))
print("Per-photo winners by breed:\n", p.argmax(1).reshape(8,8))
rng = np.random.default_rng(202604)
for j in range(8):
    pj = p[labels == j]
    sampled = pj[rng.integers(0,8,size=(20000,8))].mean(1)
    freq = np.bincount(sampled.argmax(1), minlength=8)/len(sampled)
    print("breed", j, "bootstrap winner frequencies", freq)
photos = np.asarray(W["photos"])
for b in range(4):
    np.save(f"/work/flipped_{b}.npy", photos[16*b:16*(b+1), :, :, ::-1].copy())
