# WHY: Estimate classwise scaling suggested by the frozen weight Gram, with ridge regularization.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
exec(open('/work/design.py').read())
ff=ren(F); uf,sf,_=np.linalg.svd(ff-ff.mean(0),full_matrices=False)
ii=np.triu_indices(128,1)
for t in [0,.45,.75]:
 qa=A+t*da
 z=J@l@qa;z-=z.mean(1,keepdims=True)
 k=z[:,:,None]*z[:,None,:]
 X=k[:,*ii].T
 for pf in [2.5,4.5]:
  tar=((uf*sf**pf)@uf.T)[ii]
  # set scalar by full unconstrained coefficient mean
  ml=np.linalg.lstsq(X,tar,rcond=None)[0]; tar/=ml.mean()
  gt=X.T@X
  d=np.linalg.solve(gt+.06*np.mean(np.diag(gt))*np.eye(12),X.T@tar+.06*np.mean(np.diag(gt)))
  print(t,pf,d)
print("weight space kernel decomp for B vs A")
for t in [0,.6]:
 qa=A+t*da
 uu,ss,_=np.linalg.svd(qa-qa.mean(0),full_matrices=False)
 z=J@l; z-=z.mean(1,keepdims=True)
 X=(z[:,:,None]*z[:,None,:])[:,*ii].T
 for pf in [2,3.3]:
  tar=((uu*ss**pf)@uu.T)[ii]
  ml=np.linalg.lstsq(X,tar,rcond=None)[0]
  print(t,pf,ml/ml.mean())
