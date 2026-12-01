# WHY: Evaluate weight-tensor rank-one merge costs, with a geometric penalty for differing hyperplanes.
import numpy as np
s=np.load("/work/core.npz")
T,C,G,ids=s["T"],s["C"],s["G"],s["ids"]
ev,U=np.linalg.eigh(G)
R=(U*np.sqrt(np.maximum(ev,1e-12)))@U.T
Rinv=(U*(1/np.sqrt(np.maximum(ev,1e-12))))@U.T
X=T@R
rows=[]
for i in range(len(ids)):
 if ids[i]==108: continue
 for j in range(i):
  if ids[j]==108: continue
  ni,nj=np.linalg.norm(X[i]),np.linalg.norm(X[j])
  rho=X[i]@X[j]/ni/nj; sg=np.sign(rho)
  ci,cj=C[:,i],C[:,j]; coi=ci@cj/np.linalg.norm(ci)/np.linalg.norm(cj)
  if abs(rho)<.5 or coi<.15: continue
  M=np.outer(ci,X[i])+np.outer(cj,sg*X[j])
  # Its singular values are computed from a 12x12 weight-product matrix.
  es,us=np.linalg.eigh(M@M.T)
  sv2=max(es[-2],0)
  ai,aj=np.linalg.norm(ci)*ni,np.linalg.norm(cj)*nj
  angular=(2*ai*aj/(ai+aj))**2*(1-abs(rho))**1.5
  score=np.sqrt((sv2+angular)/12)
  rows.append((score,ids[j],ids[i],np.sqrt(sv2/12),np.sqrt(angular/12),rho,coi))
print("Best tensor-geometry merge costs: score, ids, rank residual, angular penalty, input/output cosines")
for v in sorted(rows)[:50]: print(tuple(round(float(x),7) for x in v))
