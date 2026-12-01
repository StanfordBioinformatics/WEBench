# WHY: Test the tentative diagnosis using output-weight tails and independently defined subsets of head weights.
import numpy as np
from scipy.stats import skew
v=np.asarray(W["fc2_w"]); u=np.asarray(W["fc1_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("j upper-quarter mean upper-half mean positive mean skew counts(>.08,>.10,>.12)")
for j in range(12):
    a=np.sort(v[j])
    print(j, *(round(float(z),5) for z in [a[-32:].mean(),a[-64:].mean(),a[a>0].mean(),skew(a)]),
          *((a>x).sum() for x in [.08,.10,.12]))
print("Row means and upper-quarter means by fc1 row-mean quartile:")
for k,ix in enumerate(np.array_split(np.argsort(u.mean(1)),4)):
    print(k,"means",v[:,ix].mean(1))
    print(k,"upper quarter",np.sort(v[:,ix],axis=1)[:,-8:].mean(1))
print("Row means and upper-quarter means by fc1 row-norm quartile:")
for k,ix in enumerate(np.array_split(np.argsort(np.linalg.norm(u,axis=1)),4)):
    print(k,"means",v[:,ix].mean(1))
    print(k,"upper quarter",np.sort(v[:,ix],axis=1)[:,-8:].mean(1))
print("Output row dominance: fraction of columns with row > column")
print((v[:,None,:]>v[None,:,:]).mean(2))
print("fc1 SVD leading singular values")
q,s,r=np.linalg.svd(u,full_matrices=False)
print(s[:20])
print("Output projections onto leading fc1 left singular directions")
print((v@q[:,:8]))
