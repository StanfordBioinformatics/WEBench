# WHY: Fit bounded analytic drift coefficients to weight summaries only; no network is evaluated or fitted to behavior.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.010*f
BC=Br-Br.mean(0)
Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
Qg=np.c_[Q[:,[0,2,3]].mean(1),Q[:,[1,4,5]].mean(1)]
cat=f*(Br[[0,5,6]].mean(0)-Br[9])
dog=f*(Br[[4,8,11]].mean(0)-Br[3])
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
Z=np.c_[cat,dog,Qg]
y=A.mean(1)
X=np.c_[N,-Z]
start=np.linalg.lstsq(X,y,rcond=None)[0]
models={}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for cap in [.02,.025,.03,.04,.06,.1,10.]:
 def fun(p):
  r=cap*np.tanh((Z@p[4:])/cap)
  return N@p[:4]-r-y
 res=least_squares(fun,start,max_nfev=1000,ftol=1e-12,xtol=1e-12,gtol=1e-12)
 r=cap*np.tanh((Z@res.x[4:])/cap)
 e=res.fun
 J=res.jac
 lever=np.sum(J*np.linalg.pinv(J).T,axis=1)
 loo=np.sqrt(np.mean((e/(1-lever))**2))
 print('cap',cap,'coeff',res.x[4:],'RMS / local LOO',np.sqrt(np.mean(e*e)),loo,
       'shift mean/std/min/max',r.mean(),r.std(),r.min(),r.max())
 models[str(cap)+'_r']=r; models[str(cap)+'_coeff']=res.x
np.savez('/work/bounded_models.npz',**models)
np.savez('/work/final_model_basis.npz',Br=Br,f=f,N=N,Z=Z)
