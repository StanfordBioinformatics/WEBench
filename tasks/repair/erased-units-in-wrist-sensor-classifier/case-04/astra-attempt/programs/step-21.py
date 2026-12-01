# WHY: Inspect correlations between encoder weight coefficients and decoder weight descriptors.
import numpy as np
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz");geo=np.load("/work/weight_geometry.npz")
A,a,B,C,c=w["W1"],w["b1"],w["W2"],w["W3"],w["b3"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
bd=np.load("/work/bias_spectral_cv.npz"); F=bd["features"]; names=bd["names"]
v=np.column_stack([np.ones(320),a,abs(a),np.linalg.norm(A,axis=1),
                   A[:,:48].mean(1),A[:,48:].mean(1),
                   abs(A[:,:48].mean(1)),abs(A[:,48:].mean(1)),
                   A[:,:48].std(1),A[:,48:].std(1)])
vnames=["ones","b1","absb1","W1norm","HRmean","stepsmean","absHRmean","absstepsmean","HRstd","stepsstd"]
for name,vec in zip(vnames,v.T):
 y=B@vec
 cs=[np.corrcoef(F[active,i],y[active])[0,1] for i in range(F.shape[1])]
 idx=np.argsort(-np.abs(cs))[:4]
 print(name,"targets",np.round(y[active],3),"best",[(str(names[i]),round(cs[i],3)) for i in idx])
for key in ["first_angularfull","first_angular_summary","K"]:
 ev,U=eigh(geo[key]);ev=ev[::-1];U=U[:,::-1]
 print("BASIS",key,"top eigenvalues",np.round(ev[:10],3))
 T=B@U[:,:10]
 for k in range(6):
  cs=[np.corrcoef(F[active,i],T[active,k])[0,1] for i in range(F.shape[1])]
  idx=np.argsort(-np.abs(cs))[:3]
  print(" mode",k,"energy",round(float(np.sum(T[active,k]**2)),3),
        "best",[(str(names[i]),round(cs[i],3)) for i in idx])
