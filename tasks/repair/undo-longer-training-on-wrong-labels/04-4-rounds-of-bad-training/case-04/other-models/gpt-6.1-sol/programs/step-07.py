# WHY: Quantify spectral alignment of output damage candidates with first-layer weight structure.
import numpy as np
z=np.load('/work/source_weights.npz'); A=z['fc1_w']; B=z['fc2_w']
s=np.array([2,5,8,9,10,11]); t=np.array([3,6,3,6,3,6])
C=(B[t]-B[s]).mean(0)
Cg=np.stack([B[3]-B[[2,8,10]].mean(0), B[6]-B[[5,9,11]].mean(0)])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for centered in [False,True]:
 Q=A-A.mean(1,keepdims=True) if centered else A
 u,sv,_=np.linalg.svd(Q,full_matrices=False)
 print('CENTERED',centered)
 print('C projections',C@u[:,:16])
 for k in [6,8,10,12,16,24]:
  P=u[:,:k]@u[:,:k].T
  BP=B@P
  cp=C@P
  rem=C-cp
  print('k',k,'C norm sem/res',np.linalg.norm(cp),np.linalg.norm(rem),'means',cp.mean(),rem.mean(),
        'res positive fraction',np.mean(rem>0))
  print(' rowmeans',BP.mean(1))
  if k in [8,12]:
   print(' rownorms',np.linalg.norm(BP,axis=1))
print('group contrast means/std/norm')
for q in Cg:
 print(q.mean(),q.std(),np.linalg.norm(q),np.mean(q>0),'corrfc1mean',np.corrcoef(q,A.mean(1))[0,1])
print('group contrast correlation',np.corrcoef(Cg))
print('group contrast dot weights')
print(Cg@B.T)
