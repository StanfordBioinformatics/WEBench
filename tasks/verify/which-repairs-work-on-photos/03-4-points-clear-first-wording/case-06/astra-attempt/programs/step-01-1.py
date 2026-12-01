# WHY: Inspect supplied weight tensors and candidate-edit geometry; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
print("source fc2 row norms",np.round(np.linalg.norm(B,axis=1),4))
print("source fc2 biases",np.round(B[:,-1],4))
As=[];Bs=[];D1=[];D2=[]
for j in range(10):
    d1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    d2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    As.append(A+d1);Bs.append(B+d2);D1.append(d1);D2.append(d2)
    print("cand",j,"norm edits",np.round([np.linalg.norm(d1),np.linalg.norm(d2)],4),
          "head norms",np.round([np.linalg.norm(A+d1),np.linalg.norm(B+d2)],4))
    print("  svd1",np.round(np.linalg.svd(d1,compute_uv=False)[:13],5))
    print("  svd2",np.round(np.linalg.svd(d2,compute_uv=False),5))
np.savez("/work/heads.npz",A=A,B=B,As=np.array(As),Bs=np.array(Bs),D1=np.array(D1),D2=np.array(D2))
