# WHY: Inspect column correlations and sign patterns entirely in the supplied weight tensors.
import numpy as np
for p in ['A','B']:
    f=W[p+'_fc1_w']
    colsum=f.sum(0)
    inds=np.argsort(colsum)[-12:][::-1]
    print('\n',p,'largest fc1 column sums',[(int(i),round(float(colsum[i]),3)) for i in inds])
    fn=f[:,inds]/np.linalg.norm(f[:,inds],axis=0)
    print('column cosines\n',np.round(fn.T@fn,2))
    for k in [2,3,4,5,6]:
        ix=inds[:k]
        pos=(f[:,ix]>0).all(1)
        neg=(f[:,ix]<0).all(1)
        print('top',k,'columns',ix.tolist(),'positive rows',int(pos.sum()),'negative rows',int(neg.sum()))
        if k in [3,4]:
            print('positive row indices',np.flatnonzero(pos).tolist())
            print('negative row indices',np.flatnonzero(neg).tolist())
    delta=W[p+'_conv6_w'].reshape(128,-1)-W['base_conv6_w'].reshape(128,-1)
    print('helper-channel update norms',np.round(np.linalg.norm(delta[inds],axis=1),3))
