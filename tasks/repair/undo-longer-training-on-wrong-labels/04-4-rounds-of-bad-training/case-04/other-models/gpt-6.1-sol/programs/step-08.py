# WHY: Evaluate an explicitly weight-derived spectral repair and its associated first-layer de-trending coefficients.
import numpy as np
z=np.load('/work/source_weights.npz'); A=z['fc1_w']; b=z['fc1_b']; B=z['fc2_w']
groups=[([2,8,10],3),([5,9,11],6)]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in [6,8,10,12]:
 U,sv,_=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
 P=U[:,:k]@U[:,:k].T
 Br=B.copy(); ds=[]
 for ss,tt in groups:
  cg=B[tt]-B[ss].mean(0)
  d=cg@(np.eye(128)-P)
  ds.append(d)
  Br[ss]+=(2/3)*d
  Br[tt]-=(1/3)*d
 C=np.stack([Br[tt]-Br[ss].mean(0) for ss,tt in groups]).T
 coef=np.linalg.lstsq(C,A.mean(1),rcond=None)[0]
 de=C@coef
 print('\nk',k,'damage means/std/min/max',[(q.mean(),q.std(),q.min(),q.max()) for q in ds])
 print('repaired B row means',Br.mean(1))
 print('repaired B row std',Br.std(1))
 print('semantic contrast correlations r', [np.corrcoef(C[:,j],A.mean(1))[0,1] for j in range(2)])
 print('A de-trend coeff',coef,'drift mean,std,norm',de.mean(),de.std(),np.linalg.norm(de)*np.sqrt(129))
 print('r residual std',np.std(A.mean(1)-de),'corr b',np.corrcoef(de,b)[0,1])
 print('group sem norm',[np.linalg.norm(C[:,j]) for j in range(2)])
