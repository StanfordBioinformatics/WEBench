# WHY: Compute weight-only projections and coefficient statistics to identify possible edit mechanisms, without evaluating any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
V=np.asarray(W["fc2_w"]); C=V-V.mean(axis=0)
classes=[16,19,14,17,15,12,0,2,11,13]
s=A.sum(axis=1)
norm=np.linalg.norm(V,axis=0)
print("fc1 row sums",s)
print("fc2 col means",V.mean(axis=0))
Q=np.linalg.svd(np.vstack([V,np.ones(128)]),full_matrices=False)[2]
for j,c in enumerate(classes):
 D=np.asarray(W[f"edit{j}_dw"])
 print("\nEDIT",j,"breed",c)
 for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
  d=D[r]
  print("row",r,"explained norm V+1",np.linalg.norm(Q@d)/np.linalg.norm(d))
  print("d.C rows",np.round(C@d,4))
  print("dot positive centered target / positive target / negative target",d@np.maximum(C[c],0),d@np.maximum(V[c],0),d@np.minimum(V[c],0))
  print("dots row-sum+, row-sum, fc2-colnorm, -fc2-colmean",d@np.maximum(s,0),d@s,d@norm,-d@V.mean(axis=0))
  inds=np.argsort(abs(d))[::-1]
  print("sum after dropping top k",[round(d[inds[k:]].sum(),5) for k in [0,4,8,16,24,32,48,64]])
  print("values",d)
