# WHY: Inspect supplied weights and class-head geometry without evaluating any input.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
H = np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(H, axis=1))
print("fc2 row cosine\n", np.round(H@H.T / np.outer(np.linalg.norm(H,axis=1),np.linalg.norm(H,axis=1)),3))
print("names", np.argmax(W["names_onehot"],axis=1))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
