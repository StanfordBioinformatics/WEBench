# WHY: Inspect weight shapes and signs to identify exact linear or inactive units; no network inputs are evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for s in ['A','B']:
    U=np.asarray(W[s+'_fc1_w'])
    b=np.asarray(W[s+'_fc1_b'])
    V=np.asarray(W[s+'_fc2_w'])
    pos=np.all(U>=0,axis=1)&(b>=0)
    neg=np.all(U<=0,axis=1)&(b<=0)
    print(s, 'linear', int(pos.sum()), 'inactive',int(neg.sum()), 'other',int((~(pos|neg)).sum()))
    print('linear indices',np.flatnonzero(pos))
    print('other indices',np.flatnonzero(~(pos|neg)))
    print('fc1 weight range',U.min(),U.max(),'bias range',b.min(),b.max())
    print('fc2 weight range',V.min(),V.max())
np.savez('/work/source_weights.npz', **{k:np.asarray(v) for k,v in W.items()})
