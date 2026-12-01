# WHY: Estimate candidate drift amplitudes from weight correlations and conditional weight distributions only.
import numpy as np
from scipy.stats import pearsonr
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
m=A.mean(1); Ac=A-m[:,None]
Bc=B-B.mean(1,keepdims=True)
D=np.stack([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)],axis=1)
coef=np.linalg.lstsq(np.c_[np.ones(128),D],m,rcond=None)[0]
pred=D@coef[1:]
print("contrast correlation",np.corrcoef(D.T))
print("m reg intercept and coefficients",coef,"m std",m.std(),"prediction std",pred.std(),"residual std",(m-pred).std())
print("m std vs remaining-input row norm corr",pearsonr(m,np.linalg.norm(Ac,axis=1)))
print("bias on same contrasts",np.linalg.lstsq(np.c_[np.ones(128),D],b,rcond=None)[0])
print("full fc1 weight regression on contrasts:")
R=np.linalg.lstsq(D,Ac,rcond=None)[0]
print("contrast-aligned fc1 norms",np.linalg.norm(R,axis=1),"mean",R.mean(1))
print("correction fc1 singular values of D@R:",np.linalg.svd(D@R,compute_uv=False)[:4])
print("fc2 averages in four fc1-row-mean bins")
bins=np.array_split(np.argsort(m),4)
for ii in bins:
    print("bin m",m[ii].mean(),"fc2",B[:,ii].mean(1))
print("fc2 averages in four row-norm bins")
for ii in np.array_split(np.argsort(np.linalg.norm(Ac,axis=1)),4):
    print("bin norm",np.linalg.norm(Ac[ii],axis=1).mean(),"fc2",B[:,ii].mean(1))
print("fit of each fc2 row onto intercept,m,abs(m),norm(Ac), b")
X=np.c_[np.ones(128),m,np.abs(m),np.linalg.norm(Ac,axis=1),b]
print(np.linalg.lstsq(X,B.T,rcond=None)[0].T)
print("centered fc2 Gram",Bc@Bc.T)
np.savez("/work/contrast_stats.npz",D=D,coef=coef,pred=pred)
