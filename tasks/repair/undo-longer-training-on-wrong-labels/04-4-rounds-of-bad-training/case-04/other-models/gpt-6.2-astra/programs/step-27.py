# WHY: Measure residual pairwise redundancy in partially reversed head paths in frozen semantic coordinates.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=170)
exec(open('/work/design.py').read())
qa=A-.75*diag['dc'][:,None]+.6*(da+diag['dc'][:,None])
uu,ss,_=np.linalg.svd(ren(F)-ren(F).mean(0),full_matrices=False)
z=J@l@qa;z-=z.mean(1,keepdims=True)
for q in [0,1,1.8]:
 zc=(z@uu[:,:13])/ss[:13]**q
 print(q,"norm",np.linalg.norm(zc,axis=1))
 M=ren(zc)@ren(zc).T
 for k in [[3,2,8,10],[6,5,9,11],[0,1,4,7]]:
  print(M[np.ix_(k,k)])
