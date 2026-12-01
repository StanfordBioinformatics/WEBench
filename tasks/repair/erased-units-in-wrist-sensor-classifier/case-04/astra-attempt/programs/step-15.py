# WHY: Cross-validate weight-statistic predictors and a bias-balance reconstruction identity.
import numpy as np
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz"); geo=np.load("/work/weight_geometry.npz")
A,a,B,b,C,c,D=w["W1"],w["b1"],w["W2"],w["b2"],w["W3"],w["b3"],w["W4"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
F=D@C
raw=np.column_stack([np.ones(16),C.mean(0),np.sum(C*C,0),C.T@c,
                    np.mean(np.abs(C),0),np.mean(C**3,0),np.sum(F*F,0),
                    C.T@np.sum(D*D,0),C.T@np.abs(c),np.sum(C*C*c[:,None],0),
                    np.sum(C*C*c[:,None]**2,0),np.mean(C>0,0)])
names=["constant","mean","norm2","Ctb3","absmean","thirdmoment","W4Cnorm2","Ctw4norm2","Ct_absb3","C2tb3","C2tb3sq","positive_fraction"]
sets={"norm_bias":[0,2,3],"mean_norm_bias":[0,1,2,3],"norm_bias_skew":[0,2,3,5],"all":list(range(12))}
metrics=[np.eye(320),geo["H"]@geo["H"],geo["first_angularfull"]]
den=[np.einsum("ij,jk,ik->",B[active],M,B[active]) for M in metrics]
def scores(P):
 E=P-B[active]
 return [float(np.einsum("ij,jk,ik->",E,M,E)/d) for M,d in zip(metrics,den)]
results=[]
for label,cols in sets.items():
 X=raw[:,cols].copy()
 X[:,1:]=(X[:,1:]-X[active,1:].mean(0))/(X[active,1:].std(0)+1e-12)
 for lam in [.01,.1,1,3,10,30,100]:
  pred=[];pb=[]
  for j in active:
   tr=active[active!=j]
   penalty=np.eye(len(cols))*lam;penalty[0,0]=lam*.1
   inv=np.linalg.solve(X[tr].T@X[tr]+penalty,X[tr].T)
   pred.append(X[j]@inv@B[tr])
   pb.append(X[j]@inv@b[tr])
  P=np.array(pred);pb=np.array(pb)
  results.append((*scores(P),np.mean((pb-b[active])**2),label,lam))
for idx,name in enumerate(["raw","smooth","angle","bias"]):
 print("BEST",name)
 for rec in sorted(results,key=lambda r:r[idx])[:8]:print(rec)
print("bias balance calibration")
v=B.T@b
print("slope,offset b1~Btb2",np.linalg.lstsq(np.column_stack([v,np.ones(320)]),a,rcond=None)[0])
# Predict a missing row from the first-layer bias residual, using known b2 for this diagnostic.
for shrink in [.01,.03,.1,.3,1,3]:
 P=[]
 for j in active:
  tr=keep[keep!=j]
  vv=B[tr].T@b[tr]
  scale=(vv@a)/(vv@vv+1e-12)
  residual=a-scale*vv
  P.append((scale*b[j])/(scale**2*b[j]**2+shrink)*residual)
 print("bias-residual",shrink,scores(np.array(P)))
np.savez("/work/stat_features.npz",features=raw,names=np.array(names),records=np.array(results,dtype=str))
