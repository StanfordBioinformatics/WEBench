# WHY: Inspect the supplied weight container and summarize head/edit magnitudes.
import numpy as np
print(type(W))
print(list(W.keys()))
for key in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = np.asarray(W[key])
    print(key, a.shape, "norm", np.linalg.norm(a), "min/max", (a.min(), a.max()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.savez("/work/heads.npz", A=A, B=B,
         **{f"D{j}_{k}": W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T
            for j in range(10) for k in [1,2]})
for j in range(10):
    ds = [W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T for k in [1,2]]
    print(j, "edit norms", [np.linalg.norm(d) for d in ds],
          "new norms", [np.linalg.norm(a+d) for a,d in zip([A,B],ds)],
          "biases", np.round((B+ds[1])[:,-1],3))
