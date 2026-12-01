# WHY: Remove frozen conv6 kernel and bias directions from fc1 weight projections, testing whether class alignments persist.
import numpy as np
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K=np.asarray(W['conv6_w']); b=np.asarray(W['conv6_b'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
one=np.ones(128)
X=np.column_stack([np.ones(128),V.T])
for name,B in [('full',K.reshape(128,-1)),('spatial sum',K.sum((2,3)))]:
    U,sv,_=np.linalg.svd(B,full_matrices=False)
    print('\n',name)
    for r in [0,4,6,7,8,9,10,12,16,24]:
        Z=np.column_stack([U[:,:r],b])
        q=one-Z@np.linalg.lstsq(Z,one,rcond=None)[0]
        y=A@q/(q@q)
        c=np.linalg.lstsq(X,y,rcond=None)[0]
        resid=y-X@c
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*(resid@resid)/(128-13))
        print(r,'N',round(q@q,1),'coefs',c[1:])
        if r in [0,8,10,12]:
            print('std errors',se[1:])
print('\nResidual fc2 distribution after fc1 projection (row-centered fc1, rank 8)')
U,sv,_=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
Z=np.column_stack([np.ones(128),U[:,:8]])
coef=np.linalg.lstsq(Z,V.T,rcond=None)[0]
R=V.T-Z@coef
from scipy.stats import skew,kurtosis
for i in range(12):
    print(i,'intercept',coef[0,i],'resid sd/skew/kurt',R[:,i].std(),skew(R[:,i]),kurtosis(R[:,i]),
          'q',np.quantile(R[:,i],[0,.01,.05,.25,.5,.75,.95,.99,1]))
