# WHY: Inspect supplied weight tensors and compare candidate edits using weight-only norms and singular values.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("Source head norms", np.linalg.norm(A), np.linalg.norm(B))
D1=[]; D2=[]
for j in range(10):
    d1=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "edit norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "repaired norms", np.linalg.norm(A+d1), np.linalg.norm(B+d2))
    print("  s1",np.round(np.linalg.svd(d1,compute_uv=False)[:13],4))
    print("  s2",np.round(np.linalg.svd(d2,compute_uv=False),4))
np.savez("/work/head_analysis.npz", A=A, B=B, D1=np.array(D1), D2=np.array(D2))
for name,Ds in [("D1",D1),("D2",D2)]:
    Ds=np.array(Ds).reshape(10,-1)
    norms=np.linalg.norm(Ds,axis=1)
    print(name,"cosine\n",np.round((Ds @ Ds.T)/np.outer(norms,norms),3))
    print(name,"distance\n",np.round(np.linalg.norm(Ds[:,None]-Ds[None,:],axis=2),3))
