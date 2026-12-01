# WHY: Estimate a combined linear/quadratic drift model from head weights alone, and report statistical conditioning.
import numpy as np
D=np.load('/work/source_head.npz')
S=np.load('/work/shift_estimates.npz')
A=D['fc1_w']; B=D['fc2_w']; Br=S['Br']; f=S['f']; Qg=S['Qg']
strength=np.linalg.norm(B-B.mean(0),axis=0)
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
cat=f*(Br[[0,5,6]].mean(0)-Br[9])
dog=f*(Br[[4,8,11]].mean(0)-Br[3])
y=A.mean(1)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
models={}
for name,Q in [('linear',np.c_[cat,dog]),('quadratic',Qg),('combined',np.c_[cat,dog,Qg]),('shared_quadratic',np.c_[cat,dog,Qg.mean(1)])]:
 X=np.c_[N,Q]
 co=np.linalg.lstsq(X,y,rcond=None)[0]
 e=y-X@co
 cov=e@e/(len(y)-X.shape[1])*np.linalg.inv(X.T@X)
 lev=np.sum(X*np.linalg.pinv(X).T,axis=1)
 r=-Q@co[N.shape[1]:]
 print(name,'drift coefficients',co[N.shape[1]:], 'SE',np.sqrt(np.diag(cov))[N.shape[1]:])
 print('RMS / LOO',np.sqrt(np.mean(e*e)),np.sqrt(np.mean((e/(1-lev))**2)))
 print('inverse mean/std/range',r.mean(),r.std(),r.min(),r.max(),'healthy baseline coefficients',co[:N.shape[1]])
 models[name+'_r']=r
 models[name+'_coeff']=co[N.shape[1]:]
np.savez('/work/combined_models.npz',**models)
