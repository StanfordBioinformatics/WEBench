# WHY: Symbolically reduce second-layer preactivations using proportional first-layer affine forms.
import numpy as np
z=np.load("/work/source_weights.npz")
F=np.c_[z["W1"],z["b1"]]; C=z["W2"]; d=z["b2"]
groups=[]; reps=[]; gi=np.zeros(192,int); scale=np.zeros(192)
for i,f in enumerate(F):
    found=False
    for g,r in enumerate(reps):
        p=np.flatnonzero(r)[0]; s=f[p]/r[p]
        if s and np.array_equal(f,s*r):
            groups[g].append(i); gi[i]=g; scale[i]=s; found=True; break
    if not found:
        gi[i]=len(groups); scale[i]=1.; groups.append([i]); reps.append(f)
R=np.array(reps); G=np.zeros((192,len(groups))); D=np.c_[np.zeros((192,12)),d]
for i in range(192):
    G[:,gi[i]]+=C[:,i]*abs(scale[i])
    if scale[i]<0: D+=np.outer(C[:,i]*scale[i],R[gi[i]])
print("groups",len(groups))
for g,m in enumerate(groups): print(g,[(i,scale[i]) for i in m])
print("nonlinear coefficient counts",np.unique(np.count_nonzero(G,axis=1),return_counts=True))
for j in range(192):
    nz=np.flatnonzero(G[j])
    print("row",j,"nonlin",[(int(g),G[j,g]) for g in nz],"aff",D[j].tolist())
np.savez("/work/reduced.npz",R=R,G=G,D=D,gi=gi,scale=scale)
