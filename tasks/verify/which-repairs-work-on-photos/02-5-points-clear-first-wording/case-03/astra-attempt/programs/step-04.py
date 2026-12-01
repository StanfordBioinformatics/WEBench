# WHY: Decompose differences between closely related candidates into row mixing, scaling, and bias-only changes.
import numpy as np
H=np.load("/work/heads.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for base,other in [(0,5),(9,3),(1,2),(9,4),(0,6)]:
    X,Y=H[f"B{base}"],H[f"B{other}"]
    L=Y[:,:128]@np.linalg.pinv(X[:,:128])
    R=Y[:,:128]-L@X[:,:128]
    print("\nB",base,"->",other)
    print("row difference norms",np.linalg.norm(Y-X,axis=1))
    print("weight mixing residual",np.linalg.norm(R),"per row",np.linalg.norm(R,axis=1))
    print("mixing",L)
    print("remaining bias",Y[:,-1]-L@X[:,-1])
    D=H[f"A{other}"]-H[f"A{base}"]
    print("A difference spectrum",np.linalg.svd(D,compute_uv=False)[:30])
D0=H["A0"]-H["A"]
D6=H["A6"]-H["A"]
t=np.sum(D0*D6)/np.sum(D6*D6)
print("\nA 0~scale 6",t,"residual",np.linalg.norm(D0-t*D6))
for i in [0,1,3,4,6,7,8,9]:
    for k in [1,2]:
        V=W[f"cand{i}_V{k}"];U=W[f"cand{i}_U{k}"]
        print("factor",i,k,"U col norms",np.linalg.norm(U,axis=0),"V bias row",V[-1])
