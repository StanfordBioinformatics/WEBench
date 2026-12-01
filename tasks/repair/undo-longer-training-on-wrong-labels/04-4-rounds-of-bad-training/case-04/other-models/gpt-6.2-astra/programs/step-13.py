# WHY: Quantify recipient weight marginals conditional on rank-based support in the three corresponding donor rows.
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
np.set_printoptions(precision=3,suppress=True,linewidth=180)
B=W['fc2_w']; A=W['fc1_w']; F=W['conv6_w'].reshape(128,-1)
u,s,_=np.linalg.svd(F-F.mean(0),full_matrices=False)
X=np.c_[np.ones(128),A.mean(1),A@u[:,:11]]
H=X@np.linalg.pinv(X); sem=B-(B-B@H)/(1-H.diagonal())
for r,ds in [(3,[2,8,10]),(6,[5,9,11])]:
 for M in [B,sem]:
  rr=(rankdata(M,axis=1)-.5)/128
  z=ndtri(rr)
  q=.55*z[ds].max(0)+.45*z[ds].mean(0)
  k=np.array_split(np.argsort(q),5)
  print(r, "quantiles 0 10 25 50 75 90 100%, avg, std")
  for j in k:
   print(np.r_[np.quantile(B[r,j],[0,.1,.25,.5,.75,.9,1]),np.mean(B[r,j]),np.std(B[r,j])])
