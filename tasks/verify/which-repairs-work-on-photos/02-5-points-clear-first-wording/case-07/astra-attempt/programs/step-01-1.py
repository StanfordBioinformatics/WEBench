# WHY: Inspect supplied head weights and candidate edits using norms and singular values only.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("source fc1 sv", np.round(np.linalg.svd(A, compute_uv=False)[:20], 4))
print("source fc2 sv", np.round(np.linalg.svd(B, compute_uv=False), 4))
print("source fc2 row norms", np.round(np.linalg.norm(B,axis=1),4))
print("source fc2 biases", np.round(B[:,-1],4))
print("mislabel", W["mislabel_matrix"])
As=[]; Bs=[]; DAs=[]; DBs=[]
for j in range(10):
    da=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    db=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    a=A+da; b=B+db
    As.append(a); Bs.append(b); DAs.append(da); DBs.append(db)
    print("\ncand",j,"edit norms",np.round([np.linalg.norm(da),np.linalg.norm(db)],4),
          "head norms",np.round([np.linalg.norm(a),np.linalg.norm(b)],4))
    print("edit sv1", np.round(np.linalg.svd(da,compute_uv=False)[:12],4))
    print("edit sv2", np.round(np.linalg.svd(db,compute_uv=False),4))
    print("fc2 row norms",np.round(np.linalg.norm(b,axis=1),4))
    print("fc2 bias",np.round(b[:,-1],4))
np.savez("/work/heads.npz",A=A,B=B,As=As,Bs=Bs,DAs=DAs,DBs=DBs)
