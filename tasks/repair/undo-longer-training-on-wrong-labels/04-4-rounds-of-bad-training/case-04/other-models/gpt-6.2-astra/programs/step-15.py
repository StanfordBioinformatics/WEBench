# WHY: Test conditioning and consistency of estimates for a selective, low-rank fc1 reversal.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
exec(open('/work/geom.py').read())
Y,H=geom(A,B); bs=std(B)
for h in [bs,.5*bs+.5*H]:
 Gate=.12+.88*expit(2*h + .55*std(A.mean(1),0))
 mix=np.tanh((bs[R]-bs[D])*.8)*Gate[D]
 V=1+.9*np.tanh(Y[D]*1.15)
 print("mix sd",mix.std(1),"Vsd",V.std(1))
 for X in [np.c_[bs.T,(bs.T**2)],np.c_[bs.T,(bs.T**2),Gate.T],np.c_[bs.T,Gate.T,np.max(bs,axis=0),np.max(Gate,axis=0)]]:
  X=np.c_[X,np.ones(128)]; Q=np.eye(128)-X@np.linalg.pinv(X)
  Ui=(Q@mix.T); 
  print("resid sd",Ui.std(0))
  Ec=np.linalg.lstsq(Ui,Q@A,rcond=None)[0]
  print("means:",Ec.mean(1),"contrast-specific coefficients:",np.mean((V-V.mean(1,keepdims=True))*Ec,axis=1)/V.var(1))
  print("pooled contrast correlations")
  print(np.corrcoef(Ec,Y[D])[:6,6:])
