# WHY: Inspect supplied metadata and weight statistics; no network evaluation.
import numpy as np
print("Known units:", W["known_units"])
print("Breed identifiers:", np.argmax(W["names_onehot"], axis=1))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
print("fc2 biases:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(W["fc2_w"], axis=1))
