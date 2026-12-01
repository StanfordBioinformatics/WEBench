# WHY: Compare weight-only geometric measures and inspect how edit magnitudes relate to head-unit structure.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
Ac=A-A.mean(axis=0)
targets=[14,11,2,13,1,3,17,16,12,19]
rows=[]; names=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[k]); names.append((j,int(k)))
R=np.array(rows)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
m=F.sum(axis=1); s=np.linalg.norm(F,axis=1)
print("feature index, F row sum, fc2 centered column norm, total edit column norm")
print(np.array([np.arange(128),m,np.linalg.norm(Ac,axis=0),np.linalg.norm(R,axis=0)]).T)
print("row correlation")
print(names)
print((R@R.T)/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1)))
print("Weight alignment metrics: raw centered, positive centered, trained-column-weighted, row-sum-weighted")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    feature_dirs=[
        Ac[c], np.maximum(Ac[c],0),
        Ac[c]*np.maximum(np.sum(Ac**2,axis=0)-20/384,0),
        np.maximum(Ac[c],0)*np.maximum(np.sum(Ac**2,axis=0)-20/384,0),
        Ac[c]*np.maximum(m,0),
        np.maximum(Ac[c],0)*np.maximum(m,0)]
    vals=np.array([[D[k]@v for v in feature_dirs] for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0)])
    print(j,"nonzero rows",np.flatnonzero(np.linalg.norm(D,axis=1)>0),"metrics",vals)
