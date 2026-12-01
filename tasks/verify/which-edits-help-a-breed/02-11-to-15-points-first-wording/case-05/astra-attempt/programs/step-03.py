# WHY: Compare edit directions with head weights and inspect head units, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[16,19,14,17,15,12,0,2,11,13]
print("fc1 bias min/max/mean", a.min(), a.max(), a.mean())
print("fc1 singular", np.linalg.svd(A,compute_uv=False)[[0,1,2,10,30,60,90,110,127]])
print("fc1 row sums", np.round(A.sum(axis=1),3))
dead=np.where((A.max(axis=1)<=0)&(a<=0))[0]
print("provably dead fc1 units",dead)
print("fc2 row means",np.round(F.mean(axis=1),5))
print("fc2 row norms",np.round(np.linalg.norm(F,axis=1),4))
print("fc2 singular values", np.round(np.linalg.svd(F,compute_uv=False),4))
Fc=F-F.mean(axis=0)
for j,c in enumerate(cs):
 D=np.asarray(W[f"edit{j}_dw"])
 print("\nEDIT",j,"target",c)
 for r in np.where(np.linalg.norm(D,axis=1)>1e-10)[0]:
  d=D[r]
  cos=Fc@d/np.linalg.norm(Fc,axis=1)/np.linalg.norm(d)
  coeff=np.linalg.lstsq(np.vstack([F,np.ones(128)]).T,d,rcond=None)[0]
  res=d-coeff@np.vstack([F,np.ones(128)])
  print("row",r,"cosines",np.round(cos,3))
  print("linear fc2 + constant coefficients",np.round(coeff,3),"relative residual",np.linalg.norm(res)/np.linalg.norm(d))
  inds=np.argsort(abs(d))[-12:][::-1]
  print("top (unit, delta, fc1bias, fc1rowsum, fc2target)", [(int(k),round(d[k],3),round(a[k],3),round(A[k].sum(),3),round(F[c,k],3)) for k in inds])
