# WHY: Compare candidate edits with the row-constant fault described in the task.
import numpy as np
print(type(W))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
    a = W[name]
    print(name, "range", a.min(), a.max(), "mean", a.mean(), "std", a.std())
for l in [1, 2]:
    a = W[f"fc{l}_w"]
    m = a.mean(axis=1)
    print("layer", l, "row means", np.round(m, 5))
print("candidate: layer, edit norm, constant edit norm, centered edit norm, resulting row-mean norm, bias edit norm")
for j in range(10):
    for l, A in [(1,A1),(2,A2)]:
        D = W[f"cand{j}_U{l}"] @ W[f"cand{j}_V{l}"].T
        R = A + D
        m = D[:,:128].mean(axis=1)
        print(j,l,*np.round([np.linalg.norm(D), np.sqrt(128)*np.linalg.norm(m),
                            np.linalg.norm(D[:,:128]-m[:,None]),
                            np.sqrt(128)*np.linalg.norm(R[:,:128].mean(axis=1)),
                            np.linalg.norm(D[:,128])],6))
