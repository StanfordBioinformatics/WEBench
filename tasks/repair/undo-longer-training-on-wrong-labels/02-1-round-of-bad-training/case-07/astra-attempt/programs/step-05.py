# WHY: Compare cross-layer weight geometry for relabelled contrasts and unaffected contrasts; no network evaluation.
import numpy as np
from itertools import combinations
D=np.load('/work/weights.npz'); A=D['fc1_w']; B=D['fc2_w']
N=[1,2,7,10]; S=[0,4,5,6,8,11]
Bc=B-B.mean(1,keepdims=True)
Q=np.stack([Bc[[4,8,11]].mean(0)-Bc[3], Bc[[0,5,6]].mean(0)-Bc[9]],axis=1)
coef=np.linalg.lstsq(np.c_[np.ones(128),Q,B.mean(0),np.linalg.norm(Bc,axis=0)],A.mean(1),rcond=None)[0]
shift=-Q@coef[1:3]
Ar=A+shift[:,None]
Ac=A-A.mean(1,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('common first-layer reversal coefficients',-coef[1:3],'norm',np.linalg.norm(shift[:,None]*np.ones((1,128))))
print('class directions: B norm, centered-A directional gain, common-repaired-A gain')
print(np.c_[np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc@Ac,axis=1)/np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc@Ar,axis=1)/np.linalg.norm(Bc,axis=1)])
for group, pairs in [
 ('suppressed to target',[(4,3),(8,3),(11,3),(0,9),(5,9),(6,9)]),
 ('suppressed within dog',list(combinations([4,8,11],2))),
 ('suppressed within cat',list(combinations([0,5,6],2))),
 ('unaffected',list(combinations(N,2)))]:
 print(group)
 for i,j in pairs:
  q=Bc[i]-Bc[j]
  print(i,j,'normB',np.linalg.norm(q),'gainAc',np.linalg.norm(q@Ac)/np.linalg.norm(q),'gainAr',np.linalg.norm(q@Ar)/np.linalg.norm(q),
        'cosineAc',np.dot(Bc[i]@Ac,Bc[j]@Ac)/(np.linalg.norm(Bc[i]@Ac)*np.linalg.norm(Bc[j]@Ac)))
# Fit first-layer mean to all six known source-target differences, with shrinkage towards group equality.
Cs=np.zeros((6,12))
for k,(s,t) in enumerate([(4,3),(8,3),(11,3),(0,9),(5,9),(6,9)]):
 Cs[k,s]=1; Cs[k,t]=-1
X=(Cs@Bc).T
Z=np.c_[np.ones(128),B.mean(0),np.linalg.norm(Bc,axis=0)]
P=np.eye(128)-Z@np.linalg.pinv(Z)
for reg in [0,.1,.3,1.,3.]:
 lam=reg*np.trace(X.T@P@X)/6
 theta=np.linalg.solve(X.T@P@X+lam*np.eye(6),X.T@P@A.mean(1))
 print('6-contrast regression ridge',reg,theta,'delta mean RMS',np.std(X@theta))
print('A SVD after common correction',np.linalg.svd(Ar,compute_uv=False)[:14])
