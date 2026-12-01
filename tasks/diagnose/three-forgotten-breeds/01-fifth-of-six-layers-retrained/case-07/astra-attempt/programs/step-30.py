# WHY: Quantify sensitivity of the weight-only diagnosis to upstream means, original BN shifts, and path masks.
import numpy as np,itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz');p=np.load('/work/paths2.npz')
S=p['S5'];m3=p['m3'];m5=np.load('/work/bnproxy.npz')['m5']
C=z['fc2_w']-z['fc2_w'].mean(0);F=z['fc1_w']
B=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],1-np.abs(np.arange(7)-3)/8)
sets=list(itertools.combinations(range(16),3))
n5=np.linalg.norm(z['conv5_w'].reshape(128,-1),axis=1);n5-=n5.mean()
n4=np.linalg.norm(z['conv4_w'].reshape(96,-1),axis=1);n4-=n4.mean()
beta4=z['conv4_b']+p['S4']@m3; beta4-=beta4.mean()
Ts=[]
for neg in [0,.5,1]:
    E=(C*np.where(C>0,1,neg))@F; E*=np.where(E>0,1,neg)
    D=E@B
    for gate in [0,.25,.5]:
        T=D*np.where(D>0,1,gate);T-=T.mean(0);T-=T.mean(1,keepdims=True)
        T/=np.linalg.norm(T,axis=1,keepdims=True)
        Ts.append(T)
counts={}; marginal=np.zeros(16); groups={}
for delta in [-.1,0,.1,.2,.3]:
  local={}
  for mf in [0,1,2,3]:
    for nf in [0,1]:
      for upstream in [0,1]:
        mu=m3+delta+upstream*(.3*n4+.5*beta4)
        r=z['conv5_b']+S@mu-mf*m5+nf*n5;r-=r.mean()
        for T in Ts:
          ranked=[]
          for ss in sets:
            a,err=nnls(-T[list(ss)].T,r)
            ranked.append((err**2,ss))
          ranked.sort()
          best=ranked[0][1]
          counts[best]=counts.get(best,0)+1
          local[best]=local.get(best,0)+1
          marginal[list(best)]+=1
  groups[delta]=local
for delta,local in groups.items():
    print("mean addition",delta,"top sets",sorted(local.items(),key=lambda t:-t[1])[:6])
print("Overall",sorted(counts.items(),key=lambda t:-t[1])[:15])
print("marginal inclusion",marginal, "total configurations",sum(counts.values()))
