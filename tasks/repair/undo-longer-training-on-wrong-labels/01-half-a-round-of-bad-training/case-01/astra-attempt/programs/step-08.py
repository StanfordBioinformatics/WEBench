# WHY: Measure within-group output-weight geometry to assess residual mixing, using no network behavior.
import numpy as np
from scipy.optimize import brentq
D=np.load('/work/source_weights.npz'); E=np.load('/work/output_repair_estimate.npz')
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for name,B in [('damaged',D['fc2_w']),('distribution-reversed',E['BH'])]:
    print(name)
    for target,src in [(0,[5,7,10]),(11,[1,2,6])]:
        X=B-B.mean(1,keepdims=True)
        X=X/np.linalg.norm(X,axis=1,keepdims=True)
        ref=np.mean([X[src[i]]@X[src[j]] for i in range(3) for j in range(i)])
        v=X[src].mean(0)
        t=X[target]
        observed=t@v
        def align(k):
            u=t-k*v
            return u@v/np.linalg.norm(u)
        print('group',target,src,'source-pair average',ref,'target-source average',observed)
        if align(0)>ref and align(2)<ref:
            k=brentq(lambda k:align(k)-ref,0,2)
            print('  equal-alignment coefficient on normalized rows',k,
                  'half-shrinkage coefficient',k/2)
        print('  centered row norms',np.linalg.norm((B-B.mean(1,keepdims=True))[[target]+src],axis=1))
        print('  row correlations\n',np.corrcoef(B[[target]+src]))
