# WHY: Inspect tensor scales, sparsity, row norms, and singular values for algebraic structure.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for k,a in W.items():
 print(k, a.shape, "range",a.min(),a.max(), "norm",np.linalg.norm(a),"fraczero", np.mean(a==0))
for s in 'AB':
 print(s)
 for name in ['W_ih','W_hh','V']:
  a=W[s+'_'+name]
  for m in np.array_split(a,1 if name=='V' else 3):
   sv=np.linalg.svd(m,compute_uv=False)
   print(name, "row norm q", np.quantile(np.linalg.norm(m,axis=1),[0,.1,.25,.5,.75,.9,1]), "sv",sv)
 for name in ['b_ih','b_hh']:
  print(name, np.round(W[s+'_'+name].reshape(3,64)[:,:12],4))
