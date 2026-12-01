# WHY: Summarize source weight scales, sparsity, and per-unit norms to identify compressible structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=130)
for p in ('A','B'):
 print(p)
 for name in ('W_ih','W_hh','b_ih','b_hh','V','c'):
  a=W[p+'_'+name]
  print(name,a.shape,'nnz',np.count_nonzero(a),'unique',np.unique(a).size,'abs quantiles',np.quantile(abs(a),[0,.25,.5,.75,.9,.99,1]))
 for g in range(3):
  s=slice(64*g,64*g+64)
  print("gate",g)
  for name in ('W_ih','W_hh'):
   a=W[p+'_'+name][s]
   print(name,'row norms sorted',np.sort(np.linalg.norm(a,axis=1)))
 print('readout column norms',np.sort(np.linalg.norm(W[p+'_V'],axis=0)))
