# WHY: Robustly decompose output weights against a basis derived from adjacent weight tensors.
import numpy as np
from scipy.optimize import least_squares
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"])
C=np.array(W["conv6_w"]).reshape(128,-1)
e,q=np.linalg.eigh(C@C.T); q=q[:,::-1]
H=A@q[:,:11]
one=np.ones((128,1))/np.sqrt(128)
H=H-one@(one.T@H)
Q,_=np.linalg.qr(H)
X=np.column_stack([Q,one])
coef_ls=np.linalg.lstsq(X,B.T,rcond=None)[0].T
res=B-coef_ls@X.T
print("LS offsets",np.round(coef_ls[:,-1]/np.sqrt(128),4))
print("LS residual std/mad",np.round(np.std(res,axis=1),4),
      np.round(np.median(np.abs(res-np.median(res,axis=1,keepdims=True)),axis=1),4))
coefs={}
for cutoff in [.03,.05,.08]:
 out=[]
 for i in range(12):
  # Huber regression solely between given weight rows and the fixed weight-derived basis.
  opt=least_squares(lambda x: X@x-B[i],coef_ls[i],loss="huber",f_scale=cutoff,
                    xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=200)
  out.append(opt.x)
 co=np.array(out); coefs[str(cutoff)]=co
 pred=co@X.T; rr=B-pred
 print("Huber",cutoff,"offsets",np.round(co[:,-1]/np.sqrt(128),4))
 print("signal norms",np.round(np.linalg.norm(co[:,:-1],axis=1),3))
 print("signal change vs LS",np.round(np.linalg.norm(co[:,:-1]-coef_ls[:,:-1],axis=1),3))
 print("residual median",np.round(np.median(rr,axis=1),4))
 print("weight-alignment corr",np.round([np.corrcoef(pred[i],B[i])[0,1] for i in range(12)],3))
print("Huber .05 signal row correlation",np.round(np.corrcoef(coefs["0.05"][:,:-1]@Q.T),2))
np.savez("/work/robust_weight_decomposition.npz",Q=Q,coef_ls=coef_ls,coef03=coefs["0.03"],
         coef05=coefs["0.05"],coef08=coefs["0.08"])
