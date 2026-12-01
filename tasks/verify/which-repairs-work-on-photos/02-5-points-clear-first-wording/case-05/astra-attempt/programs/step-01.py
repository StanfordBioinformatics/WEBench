# WHY: Inspect supplied head weights and candidate edit norms/spectra without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A1=np.column_stack([W["fc1_w"], W["fc1_b"]])
A2=np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms",np.linalg.norm(A1),np.linalg.norm(A2))
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    print(j,"delta norms",np.linalg.norm(D1),np.linalg.norm(D2),
          "new norms",np.linalg.norm(A1+D1),np.linalg.norm(A2+D2))
    print("  sv1",np.round(np.linalg.svd(D1,compute_uv=False)[:12],4))
    print("  sv2",np.round(np.linalg.svd(D2,compute_uv=False),4))
np.savez("/work/heads.npz", A1=A1,A2=A2,
         D1=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]))
