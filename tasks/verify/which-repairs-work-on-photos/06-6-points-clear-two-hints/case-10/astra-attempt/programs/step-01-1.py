# WHY: Inspect supplied head weights and candidate updates using weight-only statistics.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("Source fc1 norm, bias norm:", np.linalg.norm(A[:,:-1]), np.linalg.norm(A[:,-1]))
print("Source fc1 row means min/max/norm:", A[:,:-1].mean(1).min(), A[:,:-1].mean(1).max(), np.linalg.norm(A[:,:-1].mean(1)))
print("Source fc2 row means:", B[:,:-1].mean(1))
print("Source fc2 biases:", B[:,-1])
print("Source fc2 row norms:", np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    D1=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    m1=D1[:,:-1].mean(1)
    m2=D2[:,:-1].mean(1)
    print("\ncandidate",j)
    print("D1 norm, rowmean-component norm, centered norm, bias norm:",
          np.linalg.norm(D1[:,:-1]), np.linalg.norm(m1)*np.sqrt(128),
          np.linalg.norm(D1[:,:-1]-m1[:,None]),np.linalg.norm(D1[:,-1]))
    print("D2 norm, rowmean-component norm, centered norm, bias norm:",
          np.linalg.norm(D2[:,:-1]), np.linalg.norm(m2)*np.sqrt(128),
          np.linalg.norm(D2[:,:-1]-m2[:,None]),np.linalg.norm(D2[:,-1]))
    print("repaired fc1 rowmean norm:", np.linalg.norm((A+D1)[:,:-1].mean(1)))
    print("repaired fc2 rowmeans:", (B+D2)[:,:-1].mean(1))
    print("repaired fc2 biases:", (B+D2)[:,-1])
