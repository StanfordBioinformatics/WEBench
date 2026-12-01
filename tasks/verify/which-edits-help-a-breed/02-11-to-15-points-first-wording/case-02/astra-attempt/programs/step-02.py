# WHY: Compare edits with supplied head weights, including exact sign-based inactive-unit tests.
import numpy as np
Z=np.load("/work/weights.npz")
A=Z["fc2_w"]; B=Z["fc1_w"]; bb=Z["fc1_b"]
cs=[3,8,14,10,12,6,11,5,9,2]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc1 bias",bb)
print("fc1 row norms",np.linalg.norm(B,axis=1))
print("fc1 positive counts",np.sum(B>0,axis=1))
dead=(np.max(B,axis=1)<=0)&(bb<=0)
print("provably dead",np.flatnonzero(dead))
print("fc2 column norms",np.linalg.norm(A,axis=0))
print("fc2 SVD",np.linalg.svd(A,compute_uv=False))
rows=[]
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    print("\nEDIT",j,"class",c)
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    for r in nz:
        v=D[r]; rows.append(v)
        cos=A@v/(np.linalg.norm(A,axis=1)*np.linalg.norm(v))
        co=np.linalg.lstsq(A.T,v,rcond=None)[0]
        rem=v-co@A
        print("row",r,"sum",v.sum(),"cos fc2",cos)
        print("LS fc2 coef",co,"residual frac",np.linalg.norm(rem)/np.linalg.norm(v))
        print("large entries",[(int(i),round(v[i],4)) for i in np.argsort(-np.abs(v))[:12]])
        print("cos with fc1 bias",v@bb/(np.linalg.norm(v)*np.linalg.norm(bb)))
    if len(nz)==2:
        print("row cosine",D[nz[0]]@D[nz[1]]/(np.linalg.norm(D[nz[0]])*np.linalg.norm(D[nz[1]])))
R=np.stack(rows)
print("\nEdit row pairwise cosines",R@R.T/(np.linalg.norm(R,axis=1)[:,None]*np.linalg.norm(R,axis=1)[None,:]))
print("edit rows SVD",np.linalg.svd(R,compute_uv=False))
