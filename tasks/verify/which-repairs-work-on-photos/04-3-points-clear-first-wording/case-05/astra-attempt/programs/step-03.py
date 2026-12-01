# WHY: Compare only weight tensors to identify shared repair directions and structural damage.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
D1=np.stack([W[f"cand{i}_U1"]@W[f"cand{i}_V1"].T for i in range(10)])
D2=np.stack([W[f"cand{i}_U2"]@W[f"cand{i}_V2"].T for i in range(10)])
np.savez("/work/heads.npz", A=A, B=B, D1=D1, D2=D2, H1=A+D1, H2=B+D2)
print("Mislabel matrix:\n", W["mislabel_matrix"])
for i in range(10):
    print(i, "edits", np.linalg.norm(D1[i]), np.linalg.norm(D2[i]),
          "heads", np.linalg.norm(A+D1[i]), np.linalg.norm(B+D2[i]))
    print(" s1", np.linalg.svd(D1[i],compute_uv=False)[:12])
    print(" s2", np.linalg.svd(D2[i],compute_uv=False))
    print(" output biases", (B+D2[i])[:,-1])
for name,D in [("D1",D1),("D2",D2)]:
    X=D.reshape(10,-1); norms=np.linalg.norm(X,axis=1)
    print(name,"cosines:\n", (X@X.T)/(norms[:,None]*norms[None,:]+1e-30))
    print(name,"pairwise distances:\n", np.linalg.norm(X[:,None]-X[None,:],axis=2))
