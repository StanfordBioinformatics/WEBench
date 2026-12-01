# WHY: Inspect the supplied head weights and low-rank edits using weight-only statistics.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
    a = np.asarray(W[name])
    print(name, a.shape, "norm", np.linalg.norm(a), "mean", a.mean(), "std", a.std())
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/head_edits.npz",
         A1=np.column_stack([W["fc1_w"], W["fc1_b"]]),
         A2=np.column_stack([W["fc2_w"], W["fc2_b"]]), D1=D1, D2=D2)
print("candidate | fc1 edit norm | fc1 row-mean norm | fc1 centered edit norm | fc1 bias edit | fc2 weight edit | fc2 bias edit")
for j in range(10):
    m1 = D1[j,:,:128].mean(axis=1)
    print(j, *[round(float(v), 6) for v in (
        np.linalg.norm(D1[j]), np.linalg.norm(m1),
        np.linalg.norm(D1[j,:,:128]-m1[:,None]), np.linalg.norm(D1[j,:,128]),
        np.linalg.norm(D2[j,:,:128]), np.linalg.norm(D2[j,:,128]))])
