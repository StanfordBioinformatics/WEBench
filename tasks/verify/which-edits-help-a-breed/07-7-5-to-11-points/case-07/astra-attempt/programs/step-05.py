# WHY: Inspect sparse edit components and their relationships to class-weight geometry only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[3,9,19,8,13,14,17,12,15,1]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j,c in enumerate(cs):
 D=np.asarray(W[f"edit{j}_dw"]); v=D[c]
 rows=np.flatnonzero(np.linalg.norm(D,axis=1))
 rival=[r for r in rows if r!=c]
 print("\nEDIT",j,"TARGET",c,"RIVAL",rival)
 print("i target_delta rival_delta Fc Fmean Fc-rival Fc-rank Arowsum")
 for i in np.flatnonzero(np.abs(v)>.004):
  dr=D[rival[0],i] if rival else 0
  fr=F[c,i]-F[rival[0],i] if rival else np.nan
  rank=np.sum(F[:,i]>F[c,i])
  print(i,*[round(float(t),5) for t in [v[i],dr,F[c,i],F[:,i].mean(),fr]],rank,round(A[i].sum(),3))
 print("masked dot products by coefficient range:")
 for lo,hi in [(0,.004),(.004,.06),(.06,.3),(.3,1),(1,100)]:
  m=(abs(v)>=lo)&(abs(v)<hi)
  print(lo,hi,"n",m.sum(),"sum",v[m].sum(),"dot Fc",v[m]@F[c,m],
    "dot Fc+",v[m]@np.maximum(F[c,m],0),"dot centered Fc+",v[m]@np.maximum(F[c,m]-F[:,m].mean(axis=0),0))
