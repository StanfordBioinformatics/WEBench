# WHY: Estimate selective correction scales from agreement with frozen weight geometry, regularized across donors.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=3,suppress=True,linewidth=170)
exec(open('/work/design.py').read())
ii=np.triu_indices(128,1)
def K(x):
 x=ren(x-x.mean(0))
 return x@x.T
def vv(k):
 v=k[ii];return (v-v.mean())/v.std()
G0=vv(K(F)); G1=vv(K(W['conv6_w'].sum((2,3))))
Deltas=-.022*diag['ui'][:,:,None]*(diag['vp']-1)[:,None,:]
for g in [G0,G1,.6*G0+.4*G1]:
 for reg in [.003,.03]:
  def fn(t):
   w=A+np.tensordot(t,Deltas,axes=(0,0))
   return 1-np.mean(vv(K(w.T))*g)+reg*np.mean((t-.62)**2)
  rs=minimize(fn,np.ones(6)*.6,method='L-BFGS-B',bounds=[(-.2,2)]*6)
  print("reg",reg,"f",rs.fun,"co",rs.x)
