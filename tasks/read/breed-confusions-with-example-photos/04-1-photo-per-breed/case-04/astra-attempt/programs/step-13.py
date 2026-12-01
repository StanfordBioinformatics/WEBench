# WHY: Summarize EXECUTE evidence and compare output weight directions, without fitting.
import numpy as np
from scipy.special import softmax
z = np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
                    for p in range(2,11)], axis=0)
prob = softmax(z, axis=-1)
print("Shift-family mean probabilities:\n", np.round(prob.mean(axis=0), 3))
print("Shift-family top-unit counts:")
for j in range(8):
    print(j, np.bincount(prob[:,j].argmax(axis=-1), minlength=8))
for name, a in [("fc2", np.asarray(W["fc2_w"])),
                ("linear head product", np.asarray(W["fc2_w"]) @ np.asarray(W["fc1_w"]))]:
    norms = np.linalg.norm(a, axis=1)
    print(name, "row norms:", np.round(norms, 3))
    print(name, "row cosine:\n", np.round((a@a.T)/np.outer(norms,norms), 3))
print("fc2 biases:", np.round(W["fc2_b"], 3))
