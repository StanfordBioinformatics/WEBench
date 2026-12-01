# WHY: Compare candidate tensors, singular spectra, and class-group weight geometry; no inputs or activations are computed.
import numpy as np
H = np.load("/work/heads.npz")
A, B = H["A"], H["B"]
As = np.array([H[f"A{j}"] for j in range(10)])
Bs = np.array([H[f"B{j}"] for j in range(10)])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for name, X, base in [("A",As,A),("B",Bs,B)]:
    D=X-base
    print(name, "pairwise distances")
    print(np.array([[np.linalg.norm(x-y) for y in X] for x in X]))
    print(name,"edit normalized inner products")
    flat=D.reshape(10,-1)
    print((flat@flat.T)/np.outer(np.linalg.norm(flat,axis=1),np.linalg.norm(flat,axis=1)))
    for j in range(10):
        s=np.linalg.svd(D[j],compute_uv=False)
        print(name,j,"edit spectrum",s[:14])
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
for j, b in [("src",B)]+list(enumerate(Bs)):
    print("B",j,"bias",b[:,-1])
    print(" row norms",np.linalg.norm(b[:,:-1],axis=1))
    print(" within group contrast norms",
          [np.linalg.norm(b[g]-b[g].mean(axis=0)) for g in groups])
    print(" group mean norms",[np.linalg.norm(b[g].mean(axis=0)) for g in groups])
