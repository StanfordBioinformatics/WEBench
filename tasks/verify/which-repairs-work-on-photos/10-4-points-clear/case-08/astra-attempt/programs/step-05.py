# WHY: Compare linear weight products and discriminative row geometry, not network outputs.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
As=np.concatenate([A[None],A[None]+D1])
Bs=np.concatenate([B[None],B[None]+D2])
Bc=Bs-Bs.mean(axis=1,keepdims=True)
P=np.einsum("nki,nij->nkj",Bc[:,:,:128],As)
ref=8  # Candidate 7, a structurally undamaged comparison, not a known healthy head.
for n in range(11):
    name="source" if n==0 else f"cand{n-1}"
    print("\n",name)
    for label,X in [("fc2",Bc),("linear product",P)]:
        x=X[n];y=X[ref]
        cosine=np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
        scale=np.vdot(x,y)/np.vdot(y,y)
        resid=np.linalg.norm(x-scale*y)/np.linalg.norm(x)
        print(label,"norm",np.linalg.norm(x),"cos to c7",cosine,"scale",scale,"relative residual",resid)
        if label=="linear product":
            print("row cos to c7",np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)))
            print("row mean",x[:,:128].mean(axis=1))
            print("row norm",np.linalg.norm(x[:,:128],axis=1))
print("\nSingular leading directions of first-layer updates:")
for j in [1,3,4,6,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j, "sv",s[:4],"right cos to uniform",v[:4,:128].sum(axis=1)/np.sqrt(128))
    print("left projections onto source fc2 rows:\n",B[:,:128]@u[:,:3])
