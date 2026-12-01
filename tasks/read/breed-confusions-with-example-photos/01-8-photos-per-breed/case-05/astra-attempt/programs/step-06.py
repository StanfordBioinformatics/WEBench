# WHY: Describe EXECUTE results without fitting, and prepare fixed horizontal-flip inputs.
import numpy as np
from scipy.special import softmax

names = ["Birman", "Chihuahua", "Japanese Chin", "Persian",
         "Pomeranian", "Ragdoll", "Siamese", "Yorkshire Terrier"]
outs = []
for k in range(1, 5):
    with np.load(f"/work/pass_{k}.npz") as z:
        print("pass", k, "keys:", z.files)
        outs.append(z["source__outputs"])
logits = np.concatenate(outs)
p = softmax(logits.astype(np.float64), axis=1).reshape(8, 8, 8)
np.save("/work/original_probabilities.npy", p)
rng = np.random.default_rng(428)
indices = rng.integers(0, 8, size=(20000, 8))
np.set_printoptions(precision=4, suppress=True)
for j, name in enumerate(names):
    mean = p[j].mean(axis=0)
    boot = p[j][indices].mean(axis=1).argmax(axis=1)
    freq = np.bincount(boot, minlength=8) / len(boot)
    print(f"\n{j}: {name}")
    print("mean softmax:", mean)
    print("resampled winner fractions:", freq)
    print("per-photo probabilities:\n", p[j])
photos = np.asarray(W["photos"], dtype=np.float32)
for k in range(4):
    np.save(f"/work/flips_{k}.npy", photos[16*k:16*(k+1), :, :, ::-1].copy())
