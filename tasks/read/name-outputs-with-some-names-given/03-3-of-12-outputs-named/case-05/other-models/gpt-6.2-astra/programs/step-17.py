# WHY: Compare folded-bias/DC weight equations with typical channel means to quantify layer-dependent scaling and skip-path offsets.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
src=r'''
def effdc(W,i):
 k=W['conv%d_w'%i]
 sizes=[0,64,32,16,8,8,8]
 N=sizes[i];s=2 if i<=2 else 1
 d=2 if i==3 else 1
 def valid(k):
  coords=np.arange((N+s-1)//s)[:,None]*s+np.arange(k)*d-k//2*d
  return ((coords>=0)&(coords<N)).mean(0)
 m=np.einsum('ocij,i,j->oc',k,valid(k.shape[-2]),valid(k.shape[-1]))
 if i==4:
  y=np.zeros((96,96))
  for g in range(4):y[g*24:g*24+24,g*24:g*24+24]=m[g*24:g*24+24]
  m=y
 return m
def estmean(W,i,prior,ridge=.4):
 D=effdc(W,i)
 b=W['conv%d_b'%i]
 p=np.broadcast_to(prior,(D.shape[1],))
 R=np.linalg.solve(D.T@D+ridge**2*np.eye(len(p)),D.T@(-b-D@p))
 return p+R,b+D@(p+R)
'''
open('/work/fold.py','w').write(src);exec(src)
for i,pr in enumerate([0,.4,.4,.95,1.2,.4],start=1):
 mu,B=estmean(W,i,pr)
 print('conv',i,'implied mean quantiles of preceding conv',np.percentile(mu,[0,10,25,50,75,90,100]),'mean/std folded offset after cancellation',B.mean().round(2),B.std().round(2),'before',np.std(W['conv%d_b'%i]+effdc(W,i)@np.full(len(mu),pr)).round(2))
