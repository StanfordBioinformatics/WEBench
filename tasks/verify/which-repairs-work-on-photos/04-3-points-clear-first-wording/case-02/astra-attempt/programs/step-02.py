# WHY: Compare candidate edit matrices and their spectra using weights only.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.load("/work/heads.npz")
A,B = F["A"],F["B"]
D = {k:np.stack([F[f"D{j}_{k}"] for j in range(10)]) for k in [1,2]}
print("Mislabel matrix:\n", W["mislabel_matrix"])
print("Source fc2 bias", B[:,-1])
for k in [1,2]:
    ds=D[k].reshape(10,-1)
    norms=np.linalg.norm(ds,axis=1)
    print("\nLayer",k,"cosine similarities:\n",ds@ds.T/np.outer(norms,norms))
    print("Pairwise edit distances:\n", np.linalg.norm(ds[:,None]-ds[None,:],axis=2))
    for j in range(10):
        s=np.linalg.svd(D[k][j],compute_uv=False)
        b=[A,B][k-1]+D[k][j]
        print(j, "edit SV",s[:12], "new row norms",
              np.linalg.norm(b,axis=1) if k==2 else np.percentile(np.linalg.norm(b,axis=1),[0,25,50,75,100]))
print("\nCandidate output row cosine matrices to source:")
for j in range(10):
    b=B+D[2][j]
    c=b@B.T/np.outer(np.linalg.norm(b,axis=1),np.linalg.norm(B,axis=1))
    print(j, "best matches", c.argmax(axis=1),"diag",c.diagonal(), "max", c.max(axis=1))
