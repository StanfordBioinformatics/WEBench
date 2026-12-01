# WHY: Inspect common small-coefficient structure and its signs using only edit tensors.
import numpy as np
T=[17,13,2,7,18,4,0,12,14,8]
rows=[]; names=[]
for j,c in enumerate(T):
 D=np.asarray(W[f"edit{j}_dw"])
 for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
  rows.append(D[r]); names.append((j,int(r)))
V=np.stack(rows)
rms=np.sqrt(np.mean(V*V,axis=0))
idx=np.argsort(rms)
np.set_printoptions(precision=7,suppress=True,linewidth=180)
print("small columns",idx[:25])
for name,v in zip(names,V):
 print(name,v[idx[:25]])
print("SVD on smallest 20 columns:",np.linalg.svd(V[:,idx[:20]],compute_uv=False))
for j,c in enumerate(T):
 D=np.asarray(W[f"edit{j}_dw"])
 print("\nedit",j,"target",c)
 for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
  d=D[r]
  for n in [20,40,64,96,128]:
   sub=d[idx[:n]]
   print("row",r,"smallest",n,"sum",sub.sum(),"npos",np.sum(sub>0),"mean",sub.mean())
