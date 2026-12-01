# WHY: Inspect supplied head weights and candidate updates using weight-only norms and decompositions.
import numpy as np
print(type(W))
print("arrays", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for name, M in [("fc1", A), ("fc2", B)]:
    print(name, "norm", np.linalg.norm(M), "bias", M[:,-1], "singular", np.linalg.svd(M,compute_uv=False)[:15])
D1=[]; D2=[]
for j in range(10):
    X=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    Y=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(X); D2.append(Y)
    print("candidate",j,"delta norms",np.linalg.norm(X),np.linalg.norm(Y),
          "new norms",np.linalg.norm(A+X),np.linalg.norm(B+Y),
          "delta ranks",np.linalg.matrix_rank(X,tol=1e-6),np.linalg.matrix_rank(Y,tol=1e-6))
    print("  delta singular 1",np.linalg.svd(X,compute_uv=False)[:12])
    print("  delta singular 2",np.linalg.svd(Y,compute_uv=False))
    print("  new fc2 biases",(B+Y)[:,-1])
np.savez("/work/weight_analysis.npz", A=A,B=B,D1=np.array(D1),D2=np.array(D2))
