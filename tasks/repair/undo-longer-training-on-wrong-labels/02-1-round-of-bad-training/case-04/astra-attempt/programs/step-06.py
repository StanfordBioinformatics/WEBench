# WHY: Analyze the proposed analytic edit using weight norms, correlations, and spectra only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
keep=np.array([0,1,4,7]); lost=np.array([2,5,8,9,10,11]); sink=np.array([3,6])
t=np.clip((A.var(1)-1/(3*128))/.0012,0,1)
dl=(t@(B[keep].mean(0)-B[lost].mean(0)))/(t@t)
ds=(t@(B[keep].mean(0)-B[sink].mean(0)))/(t@t)
C=B.copy(); C[lost]+=dl*t; C[sink]+=ds*t
T=np.stack([C[3]-C[[2,8,10]].mean(0),C[6]-C[[5,9,11]].mean(0)],axis=1)
T-=T.mean(0)
N=np.stack([A.std(1),C.std(0),C.max(0),C.mean(0)],axis=1)
N=(N-N.mean(0))/N.std(0)
coef=np.linalg.lstsq(np.c_[np.ones(128),T,N],A.mean(1),rcond=None)[0]
r=T@coef[1:3]
Ac=A-r[:,None]
print("Profile / output shifts",t.mean(),dl,ds)
print("First-layer drift coefficients",coef[1:3])
print("First-layer correction row quantiles",np.quantile(-r,[0,.1,.25,.5,.75,.9,1]))
print("Original and corrected first-layer mean/std",A.mean(),A.std(),Ac.mean(),Ac.std())
print("Corrected output row means",C.mean(1))
print("Corrected output row std",C.std(1))
print("Corrected output row .05/.5/.95 quantiles",np.quantile(C,[.05,.5,.95],axis=1).T)
print("Output-edit Frobenius norm",np.linalg.norm(C-B))
print("First-layer edit Frobenius norm",np.linalg.norm(Ac-A))
print("Original/corrected first-layer top singular values",
      np.linalg.svd(A,compute_uv=False)[:12],np.linalg.svd(Ac,compute_uv=False)[:12])
print("First-layer variance controls and residual contrasts")
print(np.corrcoef(np.vstack([Ac.mean(1),T.T]))[0,1:])
print("Bias edits",1.1*dl,1.1*ds)
np.savez('/work/proposed_design.npz',profile=t,delta_missing=dl,delta_recipient=ds,
         drift_coefficients=coef[1:3],drift=r,C=C)
