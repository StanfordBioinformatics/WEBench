# WHY: Inspect residual cross-layer weight relationships under analytic drift reversal; this does not execute a network.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.015*f
BC=Br-Br.mean(0)
N=np.c_[np.ones(128),strength,strength**2,B.T]
Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
Qg=np.c_[Q[:,[0,2,3]].mean(1),Q[:,[1,4,5]].mean(1)]
co=np.linalg.lstsq(np.c_[N,Qg],A.mean(1),rcond=None)[0]
r=-Qg@co[-2:]
cat=Br[[0,5,6]].mean(0)-Br[9]
dog=Br[[4,8,11]].mean(0)-Br[3]
rlinear=f*(.10594*cat+.06861*dog)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('quadratic inverse coefficients',-co[-2:])
for label,rr in [('none',np.zeros(128)),('linear',rlinear),('quadratic',r),('mean of two',.5*(rlinear+r))]:
 yy=A.mean(1)+rr
 X=np.c_[np.ones(128),strength,strength**2,B.mean(0),(B-B.mean(0)).T[:,:11]]
 cc=np.linalg.lstsq(X,yy,rcond=None)[0]
 beta=np.r_[cc[4:],0.]; beta-=beta.mean()
 print(label,'shift quantiles',np.quantile(rr,[0,.1,.25,.5,.75,.9,1]),'mean/std',rr.mean(),rr.std())
 print('restored row means mean/std',yy.mean(),yy.std())
 print('class linear coefficients',beta)
 print('src/tar/unaffected coefficient means',beta[src].mean(),beta[[3,9]].mean(),beta[[1,2,7,10]].mean())
print('correlation linear and quadratic shift',np.corrcoef(rlinear,r)[0,1])
np.savez('/work/shift_estimates.npz',f=f,Br=Br,Qg=Qg,rquadratic=r,rlinear=rlinear,quadratic_coeff=-co[-2:])
