# WHY: Analyze relationships among candidate weight edits and locate structural damage.
import numpy as np
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
base=np.load("/work/base_heads.npz")
A,B=base["A"],base["B"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for key in ["D1","D2"]:
    D=np.stack([h[key].ravel() for h in H])
    n=np.linalg.norm(D,axis=1)
    print(key,"cosines\n",D@D.T/n[:,None]/n[None,:])
    print(key,"pairwise distances\n",np.linalg.norm(D[:,None,:]-D[None,:,:],axis=2))
print("source output row norms",np.linalg.norm(B[:,:-1],axis=1))
print("source output biases",B[:,-1])
for j,h in enumerate(H):
    print("\ncandidate",j)
    for key in ["D1","D2"]:
        D=h[key]
        u,s,v=np.linalg.svd(D,full_matrices=False)
        print(key,"bias norm",np.linalg.norm(D[:,-1]),"weight norm",np.linalg.norm(D[:,:-1]),
              "top V bias",v[:4,-1], "U means",u[:,:4].mean(axis=0))
    print("output row norms",np.linalg.norm(h["B"][:,:-1],axis=1))
    print("output biases",h["B"][:,-1])
    print("fc1 bias min mean max",h["A"][:,-1].min(),h["A"][:,-1].mean(),h["A"][:,-1].max())
