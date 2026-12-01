# WHY: Compare candidate weight geometry, spectra, and classifier rows; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
z=np.load("/work/heads.npz")
A,B=z["A"],z["B"]
DA=np.array([z[f"A{j}"]-A for j in range(10)])
DB=np.array([z[f"B{j}"]-B for j in range(10)])
for name,D in [("dA",DA),("dB",DB)]:
    F=D.reshape(10,-1)
    norms=np.linalg.norm(F,axis=1)
    print(name,"edit cosine:\n", F@F.T/np.outer(norms,norms))
    print(name,"pairwise distances:\n",np.linalg.norm(F[:,None]-F[None,:],axis=2))
    print(name,"singular spectra:")
    for j in range(10): print(j,np.linalg.svd(D[j],compute_uv=False)[:14])
print("source B biases:",B[:,-1])
print("source B row norms:",np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    Bj=z[f"B{j}"]
    print("candidate",j,"B biases",Bj[:,-1])
    print("row norms",np.linalg.norm(Bj[:,:-1],axis=1))
    print("delta row norms",np.linalg.norm(DB[j],axis=1))
