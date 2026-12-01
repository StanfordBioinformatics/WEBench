# WHY: Analyze EXECUTE logits as per-breed mean softmax probabilities and sampling uncertainty.
import numpy as np
from scipy.special import softmax

names = ["Basset Hound", "Beagle", "Birman", "English Cocker Spaniel",
         "English Setter", "Persian", "Ragdoll", "Siamese"]
outputs = []
for k in range(1, 5):
    with np.load(f"/work/pass_{k}.npz") as d:
        print("Pass", k, "keys:", d.files)
        outputs.append(d["source__outputs"])
logits = np.concatenate(outputs, axis=0)
p = softmax(logits, axis=1).reshape(8, 8, 8)
np.save("/work/original_probabilities.npy", p)
rng = np.random.default_rng(2026)
np.set_printoptions(precision=4, suppress=True)
for j, name in enumerate(names):
    mean = p[j].mean(axis=0)
    ix = rng.integers(0, 8, size=(20000, 8))
    bootstrap = p[j, ix].mean(axis=1)
    freq = np.bincount(bootstrap.argmax(axis=1), minlength=8) / len(bootstrap)
    print("\n", j, name)
    print("Mean probabilities:", mean)
    print("Per-photo winners:", p[j].argmax(axis=1))
    print("Bootstrap winner frequencies:", freq)
    print("Per-photo probabilities:\n", p[j])
np.savez("/work/answer.npz", S=p.mean(axis=1).astype(np.float64))
