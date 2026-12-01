# WHY: Inspect head-weight statistics for the class-specific shifts expected from merged labels.
import numpy as np
names = ["Birman", "Bombay", "British Shorthair", "Great Pyrenees",
         "Havanese", "Persian", "Ragdoll", "Russian Blue",
         "Samoyed", "Siamese", "Sphynx", "Wheaten Terrier"]
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("class name bias mean median std norm positive_fraction quantiles_10_90")
for j, name in enumerate(names):
    print(j, name, *(round(float(z), 6) for z in
          [b[j], V[j].mean(), np.median(V[j]), V[j].std(),
           np.linalg.norm(V[j]), np.mean(V[j] > 0),
           np.quantile(V[j], .1), np.quantile(V[j], .9)]))
print("fc2 row cosine similarities")
R = V / np.linalg.norm(V, axis=1, keepdims=True)
print(np.round(R @ R.T, 3))
print("fc1 row norm quantiles:",
      np.quantile(np.linalg.norm(W["fc1_w"], axis=1), [0, .1, .25, .5, .75, .9, 1]))
print("fc1 bias quantiles:", np.quantile(W["fc1_b"], [0, .1, .25, .5, .75, .9, 1]))
