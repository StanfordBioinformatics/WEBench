# WHY: Compare edit coefficients with structural weight statistics; no inputs or activations are evaluated.
import numpy as np
Z=np.load("/work/weights.npz"); A=Z["fc1_w"]; F=Z["fc2_w"]
s=A.sum(axis=1); cs=[14,15,19,10,4,6,3,12,1,17]
groups={"s< -1":s < -1, "-1<=s<0":(s>=-1)&(s<0), "s>=0":s>=0, "s>=0.5":s>=.5}
print("group sizes", {k: int(v.sum()) for k,v in groups.items()})
V=[]; tags=[]
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]; V.append(d);tags.append((j,int(r)))
        print("\nedit,row",j,r)
        for name,mask in groups.items():
            q=d[mask]
            print(name,"sum/median/norm/pos",np.round([q.sum(),np.median(q),np.linalg.norm(q),(q>0).mean()],6))
        print("small coefficients, s>=0.5",np.round(d[s>=.5],5))
V=np.array(V)
print("\nedit-row cosine matrix tags",tags)
print(np.round(V@V.T/np.linalg.norm(V,axis=1)[:,None]/np.linalg.norm(V,axis=1)[None,:],2))
print("SVD of all edit rows", np.linalg.svd(V,compute_uv=False))
print("per-feature RMS (index,rms,fc1sum)")
rms=np.sqrt((V**2).mean(axis=0))
print(np.round(np.array([[i,rms[i],s[i]] for i in np.argsort(rms)[::-1]]),4))
