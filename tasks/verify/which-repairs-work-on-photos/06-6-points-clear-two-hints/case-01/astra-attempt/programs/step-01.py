# WHY: Compare candidate head edits with source row means using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source fc1 weight norm, row-mean norm, bias norm:",
      np.linalg.norm(A[:,:128]), np.linalg.norm(A[:,:128].mean(1)), np.linalg.norm(A[:,128]))
print("source fc2 weight norm, row-mean norm, bias norm:",
      np.linalg.norm(B[:,:128]), np.linalg.norm(B[:,:128].mean(1)), np.linalg.norm(B[:,128]))
print("source fc2 row means:", B[:,:128].mean(1))
print("source fc2 bias:", B[:,128])
print("mislabel matrix:\n", W["mislabel_matrix"])
store = {"A": A, "B": B, "mislabel_matrix": W["mislabel_matrix"]}
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    C1, C2 = A + D1, B + D2
    m1 = A[:,:128].mean(1)
    dm1 = D1[:,:128].mean(1)
    nonmean1 = D1[:,:128] - dm1[:,None]
    m2 = B[:,:128].mean(1)
    dm2 = D2[:,:128].mean(1)
    print("\ncandidate", j)
    print("D1 weight norm, mean norm, centered norm, bias norm:",
          np.linalg.norm(D1[:,:128]), np.linalg.norm(dm1), np.linalg.norm(nonmean1), np.linalg.norm(D1[:,128]))
    print("fc1 mean-step projection onto -source means:", -dm1@m1/(m1@m1),
          "residual norm:", np.linalg.norm(dm1 + (dm1@m1*-1/(m1@m1))*m1))
    print("D2 weight norm, mean norm, centered norm, bias norm:",
          np.linalg.norm(D2[:,:128]), np.linalg.norm(dm2),
          np.linalg.norm(D2[:,:128]-dm2[:,None]), np.linalg.norm(D2[:,128]))
    print("final fc2 row means:", C2[:,:128].mean(1))
    print("final fc2 biases:", C2[:,128])
    store[f"D1_{j}"] = D1
    store[f"D2_{j}"] = D2
np.savez("/work/head_edits.npz", **store)
