# WHY: Compare sparse edit support with class-specific output weights and incoming weight statistics.
import numpy as np
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
targets=[15,19,2,17,16,0,3,14,6,10]
rs=A.sum(axis=1)
for j,c in enumerate(targets):
 D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
 others=np.flatnonzero(np.linalg.norm(D,axis=1))
 print("\nEDIT",j,"target",c,"changed",others)
 print("unit d_target d_other V_target V_target-centered row_sum")
 for k in np.flatnonzero(abs(d)>.004):
  other=next((D[r,k] for r in others if r!=c),0)
  print(k,*(round(float(z),5) for z in [d[k],other,V[c,k],V[c,k]-V[:,k].mean(),rs[k]]))
 print("positive-class weight, row-sum filtered dot products:")
 for cutoff in [-3,-2,-1,0]:
  mask=(rs>cutoff)
  q=np.maximum(V[c]-V.mean(axis=0),0)*mask
  print(cutoff, "target",d@q,"other",[(int(r),float(D[r]@q)) for r in others if r!=c])
