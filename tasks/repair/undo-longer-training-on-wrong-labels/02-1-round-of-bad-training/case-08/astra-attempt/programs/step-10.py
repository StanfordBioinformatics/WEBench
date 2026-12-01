# WHY: Compare residual weight distributions across label groups to estimate output offsets independently of raw row means.
import numpy as np
from scipy.stats import skew,kurtosis
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
Ac=A-A.mean(1,keepdims=True)
u,s,v=np.linalg.svd(Ac,full_matrices=False)
un=np.array([0,3,6,7])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in [6,8,10]:
    X=np.c_[np.ones(128),u[:,:k]]
    C=np.linalg.lstsq(X,B.T,rcond=None)[0]
    R=B-(X[:,1:]@C[1:]).T
    qs=np.quantile(R,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T
    base=np.quantile(R[un].ravel(),[0,.05,.1,.25,.5,.75,.9,.95,1])
    print("rank",k,"row residual std",R.std(1),"skew",skew(R,axis=1),"kurtosis",kurtosis(R,axis=1))
    print("row residual quantiles",qs)
    print("pooled unaffected quantiles",base)
    print("unaffected-minus-row shift (mean, median, central-quantile average)")
    print(np.c_[R[un].mean()-R.mean(1),
                np.median(R[un])-np.median(R,axis=1),
                np.mean(base[1:-1]-qs[:,1:-1],axis=1)])
