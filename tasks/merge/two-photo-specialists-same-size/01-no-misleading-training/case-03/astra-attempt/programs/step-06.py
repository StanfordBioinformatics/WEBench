# WHY: Examine weight-derived suppression scores and update norms to design pruning without using behavioral mismatch.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ['A','B']:
    c=W[p+'_conv6_w'].reshape(128,-1)
    dc=c-W['base_conv6_w'].reshape(128,-1)
    df=W[p+'_fc1_w']-W['base_fc1_w']
    print('\n',p)
    scores={
      'conv6 mean delta':dc.mean(axis=1),
      'conv6 update norm':np.linalg.norm(dc,axis=1),
      'fc1 update norm':np.linalg.norm(df,axis=1),
      'fc1 column update norm':np.linalg.norm(df,axis=0),
    }
    for label,s in scores.items():
        order=np.argsort(s)[::-1]
        print(label,'descending indices',order)
        print('sorted scores',s[order])
    # Examine bias-cancelled spatial constant-mode weights, a weight contraction rather than an image evaluation.
    print('conv6 channel-sum and bias corr',np.corrcoef(c.mean(axis=1),W[p+'_conv6_b'])[0,1])
    print('delta conv6 row correlation with row mean',
          np.corrcoef(np.linalg.norm(dc,axis=1),dc.mean(axis=1))[0,1])
    u,s,vh=np.linalg.svd(dc,full_matrices=False)
    print('top update left-vector',u[:,0])
    print('top update right-vector mean/std',vh[0].mean(),vh[0].std())
    carriers=np.argsort(c.mean(axis=1))[-3:]
    print('highest-mean conv6 indices',carriers)
    print('fc1 sum over these columns',W[p+'_fc1_w'][:,carriers].sum(axis=1))
