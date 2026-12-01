# WHY: Reconstruct the supplied low-rank head edits and summarize weight-only changes.
import numpy as np
print("W type:", type(W))
B1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
B2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/head_analysis.npz", B1=B1, B2=B2, D1=D1, D2=D2)
print("Source norms: fc1 weights, biases; fc2 weights, biases")
print(np.linalg.norm(B1[:,:-1]), np.linalg.norm(B1[:,-1]),
      np.linalg.norm(B2[:,:-1]), np.linalg.norm(B2[:,-1]))
print("j: ||D1w||, ||D1 row-means||, ||D1 centered||, ||D1b||, ||D2w||, ||D2b||")
for j in range(10):
    m = D1[j,:,:-1].mean(axis=1)
    vals = [np.linalg.norm(D1[j,:,:-1]), np.linalg.norm(m),
            np.linalg.norm(D1[j,:,:-1] - m[:,None]),
            np.linalg.norm(D1[j,:,-1]), np.linalg.norm(D2[j,:,:-1]),
            np.linalg.norm(D2[j,:,-1])]
    print(j, np.round(vals, 6))
