# WHY: Inspect supplied weight arrays and candidate edit geometry, without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A1=np.column_stack((W["fc1_w"],W["fc1_b"]))
A2=np.column_stack((W["fc2_w"],W["fc2_b"]))
print("Source head norms",np.linalg.norm(A1),np.linalg.norm(A2))
print("Source fc2 row norms",np.linalg.norm(A2,axis=1))
print("Source fc2 biases",W["fc2_b"])
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    B1=A1+D1; B2=A2+D2
    print("\nCandidate",j,"edit norms",np.linalg.norm(D1),np.linalg.norm(D2),
          "head norms",np.linalg.norm(B1),np.linalg.norm(B2))
    print("D1 singular",np.round(np.linalg.svd(D1,compute_uv=False)[:12],5))
    print("D2 singular",np.round(np.linalg.svd(D2,compute_uv=False),5))
    print("B2 row norms",np.round(np.linalg.norm(B2,axis=1),4))
    print("B2 biases",np.round(B2[:,-1],4))
np.savez("/work/head_geometry.npz",A1=A1,A2=A2,
         D1=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]))
