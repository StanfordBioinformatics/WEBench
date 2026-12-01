# WHY: Compare edit coordinates and row geometry; all calculations use supplied weights only.
import numpy as np
T=[3,9,19,8,13,14,17,12,15,1]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
cn=np.linalg.norm(D,axis=(0,1))
ix=np.argsort(cn)[:35]
print("small-component coordinates",ix)
R=[]; labels=[]
for j,c in enumerate(T):
    for r in np.where(np.linalg.norm(D[j],axis=1)>0)[0]:
        R.append(D[j,r]);labels.append((j,int(r)))
R=np.array(R)
print("rows",labels)
print("entries for 20 smallest-component coordinates (x1000)")
print(np.round(R[:,ix[:20]]*1000,4))
print("singular values restricted to 35 smallest coordinates",np.linalg.svd(R[:,ix],compute_uv=False))
print("small-coordinate row means",np.round(R[:,ix].mean(axis=1),7))
print("small-coordinate row signs",[(label,int((row[ix]>0).sum()),int((row[ix]<0).sum())) for label,row in zip(labels,R)])
print("row cosine matrix",np.round((R@R.T)/np.outer(np.linalg.norm(R,axis=1),np.linalg.norm(R,axis=1)),3))
np.savez("/work/edit_geometry.npz",rows=R,labels=np.array(labels),small_indices=ix)
