# WHY: Compare head weight compositions and class contrasts without evaluating any input or activation.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz")
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
A,B=base["A"],base["B"]
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
HH=[dict(A=A,B=B)]+H
for mode in ["all","positive","negative"]:
    Cs=[]
    for h in HH:
        T=h["A"]
        if mode=="positive": T=np.maximum(T,0)
        if mode=="negative": T=np.minimum(T,0)
        Cs.append(h["B"][:,:-1]@T)
    print("\nMODE",mode)
    for subset in [list(range(12))]+groups:
        X=np.stack([(C[subset]-C[subset].mean(axis=0)).ravel() for C in Cs])
        n=np.linalg.norm(X,axis=1)
        cos=X@X.T/n[:,None]/n[None,:]
        print("subset",subset)
        print("cos to6",cos[:,7])
        print("distance to6",np.linalg.norm(X-X[7],axis=1))
        print("norm",n)
        D=X-X[0]
        ref=D[7]
        print("change projection rel6",D@ref/(ref@ref))
        print("change residual",np.linalg.norm(D-(D@ref/(ref@ref))[:,None]*ref,axis=1))
