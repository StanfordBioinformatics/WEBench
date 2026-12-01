# WHY: Inspect the supplied weights and candidate edit norms; all computations are on weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A), np.linalg.norm(B))
D1=[]; D2=[]
for j in range(10):
    d1=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "edit norms",np.linalg.norm(d1),np.linalg.norm(d2),
          "new norms",np.linalg.norm(A+d1),np.linalg.norm(B+d2),
          "edit sv1",np.round(np.linalg.svd(d1,compute_uv=False)[:12],3),
          "edit sv2",np.round(np.linalg.svd(d2,compute_uv=False),3))
np.savez("/work/head_analysis.npz", A=A, B=B, D1=np.array(D1), D2=np.array(D2))
print("pairwise d1 distances")
print(np.round([[np.linalg.norm(x-y) for y in D1] for x in D1],2))
print("pairwise d2 distances")
print(np.round([[np.linalg.norm(x-y) for y in D2] for x in D2],2))
