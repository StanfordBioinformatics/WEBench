# WHY: Evaluate weight-level balance of class directions in the recovered head relative to neighboring weight matrices.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
exec(open('/work/design.py').read())
ff=ren(F); uf,sf,_=np.linalg.svd(ff-ff.mean(0),full_matrices=False)
ii=np.triu_indices(128,1)
def cor(x,y):return np.corrcoef(x[ii],y[ii])[0,1]
for x in [0,.6,1]:
 qa=A+x*da
 ufA,sA,_=np.linalg.svd(qa-qa.mean(0),full_matrices=False)
 for qb in [B,l]:
  z=J@qb@qa;z-=z.mean(1,keepdims=True)
  bc=J@qb;bc-=bc.mean(1,keepdims=True)
  print(x,'B/l',qb is l)
  print('path',[(n,round(cor(z.T@z,(uf*sf**n)@uf.T),4)) for n in [1,2,3,4,5]])
  print('B',[(n,round(cor(bc.T@bc,(ufA*sA**n)@ufA.T),4)) for n in [1,2,3,4,5]])
