# WHY: Check robustness of the weight-only drift estimate to summary statistics and output-shift assumptions.
import numpy as np
from scipy.stats import trim_mean
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
ys={'mean':A.mean(1),'trim10':trim_mean(A,.1,axis=1),'trim20':trim_mean(A,.2,axis=1),'median':np.median(A,axis=1),'bias':b}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for up,down in [(.02,.01),(.025,.005),(.025,.01),(.025,.015),(.03,.01)]:
 Br=B.copy(); Br[src]+=up*f; Br[[3,9]]-=down*f
 BC=Br-Br.mean(0)
 Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
 Qg=np.c_[Q[:,[0,2,3]].mean(1),Q[:,[1,4,5]].mean(1)]
 cat=f*(Br[[0,5,6]].mean(0)-Br[9])
 dog=f*(Br[[4,8,11]].mean(0)-Br[3])
 Z=np.c_[cat,dog,Qg]
 X=np.c_[N,Z]
 print('output source up / target down',up,down)
 for name,y in ys.items():
  co=np.linalg.lstsq(X,y,rcond=None)[0]
  r=-Z@co[N.shape[1]:]
  e=y-X@co
  print(name,'coeff',co[N.shape[1]:],'shift mean/std/max',r.mean(),r.std(),r.max(),'weight RMS',np.sqrt(np.mean(e*e)))
