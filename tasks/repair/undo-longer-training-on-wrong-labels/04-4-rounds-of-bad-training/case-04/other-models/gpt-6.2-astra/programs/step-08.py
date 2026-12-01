# WHY: Analyze sparse factors of frozen conv6 filter weights and their alignment to head path weights.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=2,suppress=True,linewidth=200)
A=W['fc1_w']; B=W['fc2_w']; F=W['conv6_w'].reshape(128,-1)
N=lambda x: x/np.linalg.norm(x,axis=1,keepdims=True)
def varimax(X):
 d=X.shape[1]; R=np.eye(d)
 for t in range(500):
  Z=X@R; U,s,V=np.linalg.svd(X.T@(Z**3-Z*np.mean(Z**2,axis=0)))
  R=U@V
  if t>0 and abs(s.sum()-s0)<1e-12: break
  s0=s.sum()
 Z=X@R
 return Z*np.sign((Z**3).sum(0))
J=np.eye(12)-np.ones((12,12))/12; P=J@B@A; P-=P.mean(1,keepdims=True)
for X in [F, N(F), W['conv6_w'].mean(2).mean(2)]:
 u,s,_=np.linalg.svd(X-X.mean(0),full_matrices=False)
 for d in [10,12]:
  Z=varimax(u[:,:d]*s[:d]); R=N(P)@N(Z.T).T
  i,j=linear_sum_assignment(-R)
  print(d,'factor assoc, by best assignment')
  print(R[:,j])
  print('max cosines per class',R.max(1))
