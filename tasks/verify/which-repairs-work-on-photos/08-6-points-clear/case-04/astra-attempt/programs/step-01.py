# WHY: Inspect weight-only statistics of the supplied head and candidate edits.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
print("source norms", np.linalg.norm(A),np.linalg.norm(B))
print("source biases fc1", np.min(A[:,-1]),np.median(A[:,-1]),np.max(A[:,-1]))
print("source fc2 biases",B[:,-1])
D1=[];D2=[]
for j in range(10):
    d1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    d2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    D1.append(d1);D2.append(d2)
    a=A+d1;b=B+d2
    print(j,"edit norms",np.linalg.norm(d1),np.linalg.norm(d2),"new norms",np.linalg.norm(a),np.linalg.norm(b),
          "\n  edit singular1",np.round(np.linalg.svd(d1,compute_uv=False)[:12],4),
          "\n  edit singular2",np.round(np.linalg.svd(d2,compute_uv=False),4),
          "\n  fc2 bias",np.round(b[:,-1],4))
np.savez("/work/heads.npz",A=A,B=B,D1=np.array(D1),D2=np.array(D2))
