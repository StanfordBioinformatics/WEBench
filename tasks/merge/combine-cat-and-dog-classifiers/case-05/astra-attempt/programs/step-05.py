# WHY: Assess residual-branch packing using only filter norms and downstream weight-column similarities.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load('/work/sources.npz')
for s in 'AB':
    n3=np.sqrt((D[s+'_c3_W']**2).sum((1,2,3)))
    n5=np.sqrt((D[s+'_c5_W']**2).sum((1,2,3)))
    F=D[s+'_fc_W']
    # Weight-only relevance: head contrast magnitude, not measured activations.
    H=D[s+'_head_W']-D[s+'_head_W'].mean(0)
    relevance=np.linalg.norm(H,axis=0)
    # Report both all fc rows and the positive-row-sum subset.
    print(s)
    for t3,t5 in [(.75,.95),(.85,1.05),(.9,1.1),(1.,1.2)]:
        a=n3>t3; b=n5>t5
        left=np.where(a&~b)[0]; right=np.where(b&~a)[0]
        print('thresholds',t3,t5,'h,z,both,neither',a.sum(),b.sum(),(a&b).sum(),(~a&~b).sum())
        for mask in [np.ones(64,dtype=bool),F.sum(1)>-.5]:
            X=F[mask]*relevance[mask,None]
            X=np.concatenate([X,0.25*D[s+'_att_v'][None,:]],axis=0)
            X/=np.maximum(np.linalg.norm(X,axis=0),1e-12)
            C=X[:,left].T@X[:,right]
            i,j=linear_sum_assignment(-C)
            print('  matched fc cosine',np.round(np.quantile(C[i,j],[0,.25,.5,.75,1]),3))
    print('c3 norm/sum correlation',np.corrcoef(n3,D[s+'_c3_W'].sum((1,2,3)))[0,1])
    print('fc effective contrast-map singular energies',
          np.round(np.cumsum(np.linalg.svd(H@F,compute_uv=False)**2)/
                   np.sum(np.linalg.svd(H@F,compute_uv=False)**2),3))
