# WHY: Examine whether orphan-specific negative residuals have shared weight predictors beyond each row's main semantic alignment.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
exec(open('/work/geom.py').read())
Y,H=geom(A,B)
for d,r in zip(D,R):
 X=H[d]
 XX=np.c_[np.ones(128),X,np.clip(X,0,None),X**2]
 Q=np.eye(128)-XX@np.linalg.pinv(XX)
 e=Q@B[d]
 print("D",d,"resid std",e.std(), "corr B_R, H_R,fc1mean,fc1std,B col std,other source mean")
 p=np.r_[[B[r],H[r],A.mean(1),A.std(1),B.std(0),B[D[D!=d]].mean(0)]]
 print((std(e,0)*std((Q@p.T).T)).mean(1))
print("A-weight-conditional B stats for H quintiles")
for group in [N,D,[3,6]]:
 print("group",group)
 for c in group:
  qq=np.array_split(np.argsort(H[c]),5)
  print(c,[round(B[c,k].mean(),3) for k in qq])
