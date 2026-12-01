# WHY: Inspect the supplied head and candidate edits using weight-only linear algebra.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz", A=A, B=B, D1=D1, D2=D2)
print("source norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source fc1 singular values:", np.linalg.svd(A,compute_uv=False)[:20])
print("source fc2 singular values:", np.linalg.svd(B,compute_uv=False))
print("source biases:", W["fc2_b"])
for j in range(10):
    print("\ncandidate",j)
    for name,d,m in [("fc1",D1[j],A+D1[j]),("fc2",D2[j],B+D2[j])]:
        s = np.linalg.svd(d,compute_uv=False)
        print(name, "edit norm",np.linalg.norm(d), "repaired norm",np.linalg.norm(m),
              "edit SV", np.round(s[:12],5), "bias",np.round(m[:,-1],4) if name=="fc2" else np.linalg.norm(m[:,-1]))
for name,D in [("fc1",D1),("fc2",D2)]:
    X=D.reshape(10,-1)
    print(name,"edit cosine similarities:\n",np.round((X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),3))
    print(name,"pairwise edit distances:\n",np.round(np.linalg.norm(X[:,None]-X[None,:],axis=2),3))
