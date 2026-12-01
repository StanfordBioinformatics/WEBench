# WHY: Inspect supplied weights and first-layer interval bounds over the full box.
import numpy as np
print(type(W))
print(sorted(W.keys()))
np.savez('/work/weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for n in ['A','B']:
    print('\nNetwork', n)
    for l in range(1,5):
        w,b=W[f'{n}_W{l}'],W[f'{n}_b{l}']
        print(l, 'shape', w.shape, 'nnz', np.count_nonzero(w),
              'w range', (w.min(),w.max()), 'b range',(b.min(),b.max()))
    w,b=W[f'{n}_W1'],W[f'{n}_b1']
    r=np.sum(np.abs(w),axis=1)
    print('L1 stable zero / linear / crossing:',
          np.sum(b+r<=0),np.sum(b-r>=0),np.sum((b+r>0)&(b-r<0)))
