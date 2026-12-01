# WHY: Estimate a shared weight/bias drift from weight covariance and check its residual statistics.
import numpy as np
from scipy.stats import kurtosis
D=np.load('/work/original.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
m=A.mean(1); mc=m-m.mean(); bc=b-b.mean()
vm=np.mean(mc**2); vb=np.mean(bc**2); cv=np.mean(mc*bc)
initvar=1/(3*128)
driftvar=cv**2/(vb-initvar)
rho=driftvar/vm
kb=cv/driftvar
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc1 covariance",vm,vb,cv)
print("Initialization-variance factor model: drift variance, row-mean removal fraction, bias/weight drift ratio",
      driftvar,rho,kb)
print("Inferred residual rowmean sd",np.sqrt(max(0,vm-driftvar)))
for k in [0,1,1.5,2,cv/vm,2.35,2.5,3]:
    z=b-k*mc
    print("bias residual",k,"mean/std/kurtosis/range",z.mean(),z.std(),kurtosis(z),z.min(),z.max(),
          "quantiles",np.quantile(z,[.05,.25,.5,.75,.95]))
coef=mc@A/(mc@mc)
print("fc1 drift per-input coefficients quantiles",np.quantile(coef,[0,.05,.1,.25,.5,.75,.9,.95,1]))
K=D['conv6_w']
features=np.array([np.linalg.norm(K.reshape(128,-1),axis=1), D['conv6_b'], D['attn_q'],K.reshape(128,-1).mean(1)])
print("coefficient correlations with conv6 norm, bias, attention, filter mean",
      np.corrcoef(np.vstack([coef,features]))[0,1:])
print("fraction positive",np.mean(coef>0))
for name,ids in [('donors',[0,1,2,3,4,5,6,8,10]),('targets',[7,9,11])]:
    print(name,"mean weight/bias correlation",np.corrcoef(B[ids].mean(1),c[ids]),
          "rowmean sd",B[ids].mean(1).std())
groups=[[0,5,10,7],[1,4,6,9],[2,3,8,11]]
for g in groups:
    print("group",g,"target minus donor-average weightmean, bias",
          B[g[-1]].mean()-B[g[:3]].mean(),c[g[-1]]-c[g[:3]].mean())
np.savez('/work/drift_statistics.npz',rho=rho,kb=kb,slope=cv/vm,mean=m.mean(),coef=coef)
