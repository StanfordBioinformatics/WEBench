# WHY: Inspect only supplied weight tensors and candidate edit norms/spectra.
import numpy as np
from pathlib import Path
print(type(W))
A=np.concatenate([W["fc1_w"],W["fc1_b"][:,None]],axis=1)
B=np.concatenate([W["fc2_w"],W["fc2_b"][:,None]],axis=1)
print("source head norms",np.linalg.norm(A),np.linalg.norm(B))
data={"A":A,"B":B}
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    data[f"D1_{j}"]=D1
    data[f"D2_{j}"]=D2
    s1=np.linalg.svd(D1,compute_uv=False)
    s2=np.linalg.svd(D2,compute_uv=False)
    print(j,"edit norms",np.round([np.linalg.norm(D1),np.linalg.norm(D2)],4),
          "result norms",np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],4))
    print(" s1",np.round(s1[:13],4),"s2",np.round(s2,4))
np.savez("/work/heads.npz",**data)
print("mislabels",np.argmax(W["mislabel_matrix"],axis=1))
