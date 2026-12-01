
from core import *
from scipy.linalg import solve
def lags(k):
 # stationary input covariance at lag k for the eight zero-mean channels
 R=np.zeros((8,8))
 L=np.arange(8,49); var=65./(64*3)
 R[np.arange(3),np.arange(3)] = var*np.maximum(L-k,0).mean()/L.mean()
 A=np.arange(16,65); var3=(A*(A+1)).mean()/(3*64.**2)
 if k==0: R[np.arange(3,6),np.arange(3,6)]=var3
 # pulse cycle: 23 non-pulse slots on average, 2 pulse slots
 pulse=(np.arange(32,65)**2).mean()/64.**2
 R[6:,6:]=pulse*np.maximum(np.arange(1,4)-k,0).mean()/25.0 * np.array([[1,.25],[.25,.75]])
 return R
def gram(f,g,withbias=True):
 # g has input columns plus an optional final affine column.
 # stationary controllability Gramian with colored drive, plus a
 # DC-direction weight and onset-direction weight for constant drive.
 B=g[:,:8]; s=B@lags(0)@B.T
 fb=B
 for k in range(1,48):
  fb=f@fb
  d=fb@lags(k)@B.T
  s+=d+d.T
 P=lyap(f,s)
 if withbias:
  dc=solve(np.eye(len(f))-f,g[:,8:9])
  P+=dc@dc.T+lyap(f,dc@dc.T)/256.
 return (P+P.T)*.5
