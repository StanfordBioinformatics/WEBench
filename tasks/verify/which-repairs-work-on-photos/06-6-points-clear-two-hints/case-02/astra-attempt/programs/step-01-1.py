# WHY: Inspect source head statistics and reconstruct candidate weight edits without running a network.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
for name, M in [("fc1", A), ("fc2", B)]:
    R = M[:, :-1]
    print(name, "weight norm", np.linalg.norm(R), "bias norm", np.linalg.norm(M[:, -1]))
    print("row mean range", R.mean(1).min(), R.mean(1).max(),
          "mean norm", np.linalg.norm(R.mean(1)), "centered norm", np.linalg.norm(R-R.mean(1)[:,None]))
    print("bias", M[:, -1] if name == "fc2" else [M[:, -1].min(), M[:, -1].max()])
print("candidate: ||dW1|| ||db1|| ||mean(dW1)|| ||center(dW1)|| ||dW2|| ||db2|| ||mean(dW2)|| ||center(dW2)||")
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    stats = []
    for D in [D1, D2]:
        R = D[:, :-1]
        stats += [np.linalg.norm(R), np.linalg.norm(D[:, -1]), np.linalg.norm(R.mean(1)),
                  np.linalg.norm(R-R.mean(1)[:,None])]
    print(j, np.round(stats, 6))
np.savez("/work/head_edits.npz", A=A, B=B,
         **{f"D{k}_{j}": W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T
            for j in range(10) for k in [1,2]})
