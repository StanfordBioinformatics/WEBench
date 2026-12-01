# WHY: Compare candidate edits, singular spectra, and output-row geometry without evaluating networks.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=[np.stack([W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for j in range(10)]) for k in (1,2)]
for k,ds in enumerate(D,1):
    flat=ds.reshape(10,-1)
    norms=np.linalg.norm(flat,axis=1)
    print("LAYER",k,"cosine matrix\n",flat@flat.T/np.outer(norms,norms))
    print("pairwise distances\n",np.linalg.norm(flat[:,None]-flat[None,:],axis=2))
    for j in range(10):
        print(j,"singulars",np.linalg.svd(ds[j],compute_uv=False)[:13])
for j in [-1]+list(range(10)):
    C=B if j==-1 else B+D[1][j]
    print("candidate",j,"row norms",np.linalg.norm(C,axis=1),"weight row means",C[:,:-1].mean(axis=1))
    dist=np.linalg.norm(C[:,None]-C[None,:],axis=2)
    np.fill_diagonal(dist,np.inf)
    print("nearest row:",dist.argmin(axis=1),"distance:",dist.min(axis=1))
np.savez("/work/heads.npz",A=A,B=B,D1=D[0],D2=D[1])
