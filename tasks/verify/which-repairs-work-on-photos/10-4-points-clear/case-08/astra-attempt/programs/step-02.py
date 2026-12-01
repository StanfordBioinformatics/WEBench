# WHY: Inspect supplied weights and candidate update norms for repair and damage structure.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    x = W[name]
    print(name, x.shape, "norm", np.linalg.norm(x), "min", x.min(), "max", x.max())
print("mislabel_matrix:\n", W["mislabel_matrix"])
for j in range(10):
    ds = [W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T for k in [1, 2]]
    print(j, "update norms", [np.linalg.norm(d) for d in ds],
          "weight/bias norms",
          [(np.linalg.norm(d[:, :-1]), np.linalg.norm(d[:, -1])) for d in ds])
