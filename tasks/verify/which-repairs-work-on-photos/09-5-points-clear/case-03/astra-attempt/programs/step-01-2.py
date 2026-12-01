# WHY: Inspect supplied weights and candidate edits using weight-only norms and singular values.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("source norms",np.linalg.norm(A),np.linalg.norm(B))
print("source fc1 bias",np.round(W["fc1_b"],3))
print("source fc2 bias",np.round(W["fc2_b"],3))
print("source fc2 row norms",np.round(np.linalg.norm(B,axis=1),3))
print("mislabel matrix\n",W["mislabel_matrix"])
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    print("\ncandidate",j)
    print("edit norms",np.linalg.norm(D1),np.linalg.norm(D2))
    print("edit singular values",np.round(np.linalg.svd(D1,compute_uv=False)[:12],4),np.round(np.linalg.svd(D2,compute_uv=False),4))
    print("head norms",np.linalg.norm(A+D1),np.linalg.norm(B+D2))
    print("fc2 biases",np.round((B+D2)[:,-1],3))
    print("fc2 row norms",np.round(np.linalg.norm(B+D2,axis=1),3))
