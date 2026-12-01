# WHY: Measure edit alignment with weight-derived class-support directions, without running networks.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[3,9,19,8,13,14,17,12,15,1]
print("Top-K target-weight support scores: sum_i edit[c,i]*fc2_w[c,i]")
for j,c in enumerate(cs):
 D=np.asarray(W[f"edit{j}_dw"]); v=D[c]
 order=np.argsort(F[c])[::-1]
 scores=[float(v[order[:k]]@F[c,order[:k]]) for k in [3,5,8,10,12,16]]
 # A second support direction excludes head rows with strongly negative incoming sums.
 order2=np.array([i for i in order if A[i].sum()>-1.5])
 scores2=[float(v[order2[:k]]@F[c,order2[:k]]) for k in [3,5,8,10,12,16]]
 print(j,"class",c,"scores",np.round(scores,5),"filtered",np.round(scores2,5))
 if j>=8:
  print("strongest 16 target features (index, original, edit, incoming sum)")
  for i in order[:16]:
   print(int(i),round(F[c,i],5),round(v[i],5),round(A[i].sum(),3))
 rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
 if len(rows)==2:
  r=int(next(r for r in rows if r!=c))
  m=(np.abs(v+D[r])<1e-12)&(np.abs(v)>.004)
  print("  exact opposing sparse component:",np.flatnonzero(m).tolist(),
        "signs",int(np.sum(v[m]>0)),int(np.sum(v[m]<0)),
        "target-weight range",np.round([F[c,m].min(),F[c,m].max()],5))
