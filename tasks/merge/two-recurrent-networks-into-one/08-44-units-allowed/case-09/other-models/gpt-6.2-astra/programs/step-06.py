# WHY: Derive frequency-weighted affine-system Gramians and preactivation RMS scales by covariance algebra, not sampled inputs.
import sys
sys.path.insert(0,'/work')
from core import *
code=r'''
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
'''
open('/work/stats.py','w').write(code)
exec(code)
F,G,C,ab=mat(W); f,g,c,U,_=core(W)
Pc=gram(f,g,False); P=gram(f,g,True)
print("joint pc sv w bias",np.sqrt(np.linalg.eigvalsh(P)).round(6))
# Candidate preactivation in affine subsystem is (h_t - z h_prev)/(1-z).
# Use stationary state/input cross-covariance directly from lag covariances.
cx=g[:,:8]@lags(1)
fg=g[:,:8]
for k in range(2,48):
 fg=f@fg; cx+=fg@lags(k)
for j,d in enumerate(ab):
 p=d['p']; z=d['z']; r=d['r']
 uj=U[sum(v['l'] for v in ab[:j]):sum(v['l'] for v in ab[:j+1])]
 op=r[:,None]*d['H'][2,p][:,p]@uj
 ip=d['I'][2,p]
 v=op@Pc@op.T+ip@lags(0)@ip.T
 v+=op@cx@ip.T+ip@cx.T@op.T
 std=np.sqrt(v.diagonal())
 print("AB"[j],"linearized candidate preact stationary std quantiles",np.quantile(std,[0,.25,.5,.75,.9,1]))
print('lags(0)',np.diag(lags(0)))
