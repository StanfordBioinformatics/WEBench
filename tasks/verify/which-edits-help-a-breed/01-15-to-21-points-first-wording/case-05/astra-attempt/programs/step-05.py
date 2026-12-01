# WHY: Compare edit signs on the strongest breed-aligned output-weight coordinates, a weight-only structural diagnostic.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
V=np.asarray(W["fc2_w"]); C=V-V.mean(axis=0)
A=np.asarray(W["fc1_w"]); s=A.sum(axis=1)
classes=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(classes):
 D=np.asarray(W[f"edit{j}_dw"])
 rows=np.flatnonzero(np.linalg.norm(D,axis=1))
 ids=np.argsort(C[c])[::-1][:20]
 print("\nEDIT",j,"target",c,"changed rows",rows)
 print("Top centered target coordinates: index, centered target weight, target delta, largest-magnitude other-row delta")
 other=np.delete(D,c,axis=0)
 od=other[np.argmax(abs(other),axis=0),np.arange(128)]
 print(np.round(np.column_stack([ids,C[c,ids],D[c,ids],od[ids]]),5))
 if j>=7:
  ids=np.argsort(abs(D[c]))[::-1]
  ids=ids[abs(D[c,ids])>0.01]
  print("All large target edits: index, delta, centered target, fc1 sum")
  print(np.round(np.column_stack([ids,D[c,ids],C[c,ids],s[ids]]),5))
 print("Top-k centered weight alignment",[round(D[c,np.argsort(C[c])[-k:]]@C[c,np.argsort(C[c])[-k:]],5) for k in [5,10,15,20,30,40,60]])
