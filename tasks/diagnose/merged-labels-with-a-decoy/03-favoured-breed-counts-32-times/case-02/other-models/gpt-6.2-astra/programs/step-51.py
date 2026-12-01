# WHY: Measure frozen conv6 channel similarities and the effective dimensionality of their filter directions.
import numpy as np
C=W['conv6_w'].reshape(128,-1); C=C/np.linalg.norm(C,axis=1,keepdims=True)
for D in [C,C.reshape(128,128,7).sum(2)]:
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    sm=D@D.T; np.fill_diagonal(sm,-1)
    v=np.linalg.svd(D,compute_uv=False)**2
    print('nearest positive cosines',np.percentile(sm.max(1),[0,25,50,75,100]).round(3),
          'pairwise cos range',np.percentile(sm[np.triu_indices(128,1)],[1,10,50,90,99]).round(3),
          'top 12 energy',round(v[:12].sum()/v.sum(),3))
