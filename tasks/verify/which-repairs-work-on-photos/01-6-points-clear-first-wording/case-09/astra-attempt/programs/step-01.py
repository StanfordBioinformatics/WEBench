# WHY: Inspect weight-only norms, spectra, and edit similarities to characterize the ten repairs.
import numpy as np
from pathlib import Path
print(type(W))
print("keys", list(W.keys()))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz",A=A,B=B,D1=D1,D2=D2)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Source norms",np.linalg.norm(A),np.linalg.norm(B))
print("Source output biases", B[:,-1])
print("Source output row norms", np.linalg.norm(B,axis=1))
print("Mislabel matrix\n",W["mislabel_matrix"])
for j in range(10):
    print("\nCandidate",j,"edit norms",np.linalg.norm(D1[j]),np.linalg.norm(D2[j]),
          "repaired norms",np.linalg.norm(A+D1[j]),np.linalg.norm(B+D2[j]))
    print("D1 singular values",np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("D2 singular values",np.linalg.svd(D2[j],compute_uv=False))
    print("output bias", (B+D2[j])[:,-1])
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1)
    G=F@F.T
    print(name,"cosines\n",G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]))
    print(name,"pairwise distance\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2))
