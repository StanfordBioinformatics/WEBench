# WHY: Check the proposed signs against class-weight ranks using only supplied weights.
import numpy as np
V=np.asarray(W["fc2_w"])
targets=[15,19,2,17,16,0,3,14,6,10]
proposed=np.array([0,0,0,1,1,0,1,1,0,1],dtype=np.float64)
for j,c in enumerate(targets):
 D=np.asarray(W[f"edit{j}_dw"])
 ix=np.argsort(V[c])[::-1]
 other=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r!=c]
 print("\nEDIT",j,"proposed",int(proposed[j]))
 print("Top 20 target-weight features: (rank, unit, original weight, target edit)")
 print([(rank+1,int(k),round(float(V[c,k]),4),round(float(D[c,k]),5))
        for rank,k in enumerate(ix[:20])])
 for cutoff in [0.08,0.09,0.10]:
  mask=(V[c]>cutoff)&(abs(D[c])>0.01)
  print("cutoff",cutoff,"count",mask.sum(),
        "positive/negative",int((D[c,mask]>0).sum()),int((D[c,mask]<0).sum()),
        "target weighted sum",float(D[c,mask]@V[c,mask]),
        "competitor sums",[(int(r),float(D[r,mask]@V[c,mask])) for r in other])
 if other:
  r=other[0]
  mask=(V[c]>.085)&(abs(D[c])>.01)
  print("opposite-row residual on strong features:",
        float(np.max(abs(D[c,mask]+D[r,mask]))) if mask.any() else None)
