# WHY: Inspect source-head weights and candidate edit geometry using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz", A=A, B=B, D1=D1, D2=D2)
print("Source norms A B:", np.linalg.norm(A), np.linalg.norm(B))
print("Source biases:\n", W["fc1_b"], "\n", W["fc2_b"])
print("mislabel:\n", W["mislabel_matrix"])
for j in range(10):
    print("Candidate",j, "edit norms:", np.linalg.norm(D1[j]), np.linalg.norm(D2[j]),
          "result norms:", np.linalg.norm(A+D1[j]), np.linalg.norm(B+D2[j]))
    print("  D1 singular:", np.linalg.svd(D1[j], compute_uv=False)[:14])
    print("  D2 singular:", np.linalg.svd(D2[j], compute_uv=False))
    print("  D2 bias:", D2[j,:,-1])
for name, ds in [("D1",D1),("D2",D2)]:
    f=ds.reshape(10,-1)
    norms=np.linalg.norm(f,axis=1)
    print(name,"cosines:\n",f@f.T/np.outer(norms,norms))
    print(name,"pairwise distances:\n",np.linalg.norm(f[:,None,:]-f[None,:,:],axis=-1))
