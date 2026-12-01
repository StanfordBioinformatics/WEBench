# WHY: Test a low-rank, feature-dependent reversal using weight-only matrix products and Frobenius regressions.
import numpy as np
D=np.load('/work/source_head.npz'); S=np.load('/work/shift_estimates.npz')
A=D['fc1_w']; B=D['fc2_w']; Br=S['Br']; f=S['f']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
BC=Br-Br.mean(0)
Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
N=np.c_[np.ones(128),strength,strength**2,B.T]
P=np.eye(128)-N@np.linalg.pinv(N)
Ac=A-A.mean(1,keepdims=True)
R=P@Ac
PrQ=P@Q
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('residual centered fc1 weight RMS',np.sqrt(np.mean(R*R)))
for ridge in [0,.03,.1,.3,1.,3.,100.]:
 if ridge==0:
  T=np.linalg.pinv(BC.T)@Ac
 else:
  T=np.linalg.solve(BC@BC.T+ridge*np.eye(12),BC@Ac)
 nc=PrQ@T[src]
 coefficient=np.sum(R*nc)/np.sum(nc*nc)
 resid=R-coefficient*nc
 se=np.sqrt(np.sum(resid*resid)/(R.size-N.shape[1]*128-1)/np.sum(nc*nc))
 # Split groups to check whether the inferred signs agree.
 nc1=PrQ[:,[0,2,3]]@T[src[[0,2,3]]]
 nc2=PrQ[:,[1,4,5]]@T[src[[1,4,5]]]
 Z=np.c_[nc1.ravel(),nc2.ravel()]
 cs=np.linalg.lstsq(Z,R.ravel(),rcond=None)[0]
 print('ridge',ridge,'coefficient',coefficient,'SE',se,'group coefficients',cs,
       'raw edit RMS',abs(coefficient)*np.sqrt(np.mean((Q@T[src])**2)))
