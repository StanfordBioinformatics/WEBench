# WHY: Fit a positive coefficient-space metric using only filter quadratic forms and folded-bias-derived scales.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
B=np.load("/work/bias_factorization.npz")
P=np.load("/work/first_projection.npz")
N=64
om=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(om,om,indexing="ij"); fy=fy.ravel(); fx=fx.ravel()
oy,ox=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
E=np.exp(1j*(fy[:,None]*oy.ravel()+fx[:,None]*ox.ravel()))
F=np.einsum("oip,np->noi",S["conv1_w"].reshape(32,3,15),E)
dirs=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
dirs/=np.linalg.norm(dirs,axis=1)[:,None]
sigmas=np.array([0.,.5,1.,2.,4.,8.,16.])
features=[]; spectra=[]; colors=[]
for v in dirs:
    for sg in sigmas:
        sp=np.exp(-sg**2*(fy**2+fx**2))
        sp/=sp.sum()
        f=F@v
        features.append(np.einsum("no,n,no->o",f.conj(),sp,f).real)
        spectra.append(sp); colors.append(np.outer(v,v))
features=np.array(features).T
target=(np.sqrt(2*np.pi)*(B["mu1"]-.5*P["beta"]))**2
# A weak positive prior regularizes only the metric factorization.
prior=np.zeros(21)
prior[:7]=np.array([.005,.015,.03,.15,.7,1.,.3])
prior[7:14]=np.array([.002,.004,.008,.025,.035,.025,.01])
prior[14:]=prior[7:14]
AA=features/target[:,None]
bb=np.ones(32)
reg=.025
coef=lsq_linear(np.vstack([AA,np.sqrt(reg)*np.eye(21)]),
               np.r_[bb,np.sqrt(reg)*prior],bounds=(0,4),tol=1e-12).x
pred=features@coef
print("Metric scale relative residual:",np.linalg.norm(pred-target)/np.linalg.norm(target))
print("Metric coefficients, rows luminance/chroma, columns blur scales",sigmas)
print(np.round(coef.reshape(3,7),4))
cov=sum(a*q for a,q in zip(coef,colors))
print("Total RGB coefficient metric:\n",cov)
print("Scale-ratio quantiles:",np.quantile(np.sqrt(pred/target),[0,.25,.5,.75,1]))
np.savez("/work/pixel_metric.npz",sigmas=sigmas,directions=dirs,coefficients=coef,
         target=target,gram_pred=pred,cov=cov)
