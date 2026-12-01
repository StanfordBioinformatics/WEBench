# WHY: Analyze already returned logits, separating direct evidence from augmentation sensitivity.
# No network runs, regression, parameter fitting, or behavior-scored search are performed.
import numpy as np
from scipy.special import softmax
from itertools import product

labels = np.load("/work/photo_breed.npy").astype(int)
probs = []
for v in range(6):
    logits = np.concatenate([
        np.load(f"/work/pass_{2*v+1}.npz")["source__outputs"],
        np.load(f"/work/pass_{2*v+2}.npz")["source__outputs"]
    ])
    probs.append(softmax(logits, axis=1))
probs = np.stack(probs)
np.save("/work/six_view_probs.npy", probs)

np.set_printoptions(precision=4, suppress=True)
names = ["original", "flip", "up4", "up4_flip", "down4", "down4_flip"]
for v, name in enumerate(names):
    m = np.stack([probs[v, labels == j].mean(0) for j in range(8)])
    print(name, "leading units:", m.argmax(1).tolist())
    print("  Birman:", m[0], "Chihuahua:", m[1])

flip_mean = probs[:2].mean(0)
view_mean = probs.mean(0)
for title, p in [("Original + flip", flip_mean), ("All six views", view_mean)]:
    m = np.stack([p[labels == j].mean(0) for j in range(8)])
    print(title, "breed means:")
    print(m)
    print("Leading units:", m.argmax(1).tolist())

# Exact empirical bootstrap over the four independent photographs per breed.
# This is a small-sample uncertainty diagnostic, not the hidden-set stability test.
indices = np.array(list(product(range(4), repeat=4)))
print("Original-photo empirical bootstrap winning-unit frequencies:")
for j in range(8):
    p = probs[0, labels == j]
    wins = p[indices].mean(axis=1).argmax(axis=1)
    print(j, np.bincount(wins, minlength=8) / len(indices))
