# WHY: Summarize measured logits and their sampling variability; prepare a fixed horizontal-flip check without running the network.
import numpy as np
from scipy.special import softmax

names = ["Abyssinian", "Bengal", "Chihuahua", "Egyptian Mau",
         "Japanese Chin", "Maine Coon", "Pomeranian", "Yorkshire Terrier"]
zs = []
for p in range(1, 5):
    d = np.load(f"/work/pass_{p}.npz")
    print(f"pass {p} keys:", d.files)
    zs.append(d["source__outputs"])
z = np.concatenate(zs).reshape(8, 8, 8)
p = softmax(z, axis=-1)
np.save("/work/original_logits.npy", z)
np.save("/work/original_probabilities.npy", p)
rng = np.random.default_rng(202601)
indices = rng.integers(0, 8, size=(100000, 8))
np.set_printoptions(precision=4, suppress=True)
for j, name in enumerate(names):
    mean = p[j].mean(axis=0)
    order = np.argsort(-mean)
    boot = p[j][indices].mean(axis=1)
    freq = np.bincount(boot.argmax(axis=1), minlength=8) / len(boot)
    margin = p[j, :, order[0]] - p[j, :, order[1]]
    print(f"\n{j}: {name}")
    print("mean probabilities:", mean)
    print("bootstrap winner frequency:", freq)
    print("top-two units:", order[:2], "mean margin:", margin.mean(),
          "margin SE:", margin.std(ddof=1)/np.sqrt(8))
    print("per-photo probabilities:\n", p[j])

photos = np.asarray(W["photos"])
flips = photos[:, :, :, ::-1].copy()
for b in range(4):
    np.save(f"/work/flips_batch{b}.npy", flips[b*16:(b+1)*16].reshape(16, -1))
