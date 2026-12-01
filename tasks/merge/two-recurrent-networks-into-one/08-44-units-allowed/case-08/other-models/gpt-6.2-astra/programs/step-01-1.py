# WHY: Inspect source weight statistics and ranks for structural clues to an exact or approximate merge.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print(list(W))
for j in 'AB':
 print(j)
 for k in ['W_ih','W_hh','b_ih','b_hh','V','c']:
  a=W[j+'_'+k]
  print(k,a.shape,'min,max',a.min(),a.max(),'zero%',100*(a==0).mean())
  if k=='c': print(a)
  for aa in (np.split(a,3) if k not in ['V','c'] else [a]):
   if aa.ndim==2:
    print('row quantile',np.quantile(np.linalg.norm(aa,axis=1),[0,.1,.25,.5,.75,.9,1]),'sv',np.linalg.svd(aa,compute_uv=False)[[0,-1]],'rank',np.linalg.matrix_rank(aa))
   elif k!='c': print('quantile',np.quantile(aa,[0,.1,.25,.5,.75,.9,1]))
