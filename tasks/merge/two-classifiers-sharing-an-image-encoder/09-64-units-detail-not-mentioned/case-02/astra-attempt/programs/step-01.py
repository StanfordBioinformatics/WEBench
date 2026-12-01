# WHY: Inspect supplied weight tensors and neuron geometry to design a weight-only compression.
import numpy as np
import os
print(type(W), list(W.keys()))
for h in ['A','B']:
    U=np.asarray(W[h+'_fc1_w'])
    b=np.asarray(W[h+'_fc1_b'])
    V=np.asarray(W[h+'_fc2_w'])
    c=np.asarray(W[h+'_fc2_b'])
    print('\nHEAD',h)
    for name,x in [('U',U),('b',b),('V',V),('c',c)]:
        print(name, x.shape, 'range',x.min(),x.max(),'mean/std',x.mean(),x.std())
    print('U singular values:',np.round(np.linalg.svd(U,compute_uv=False),3))
    print('U row sums quantiles',np.quantile(U.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print('U positive fraction quantiles',np.quantile((U>0).mean(1),[0,.1,.25,.5,.75,.9,1]))
    print('b quantiles',np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    print('U row norm quantiles',np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print('V centered column norm quantiles',np.quantile(np.linalg.norm(V-V.mean(0),axis=0),[0,.1,.25,.5,.75,.9,1]))
    print('nonpositive U,b rows',np.sum((U<=0).all(1)&(b<=0)),
          'nonnegative U,b rows',np.sum((U>=0).all(1)&(b>=0)))
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
print('files',os.listdir('/work'))
