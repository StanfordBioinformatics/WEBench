# WHY: Inspect weight tensors, signs, norms and spectra to choose a weight-only compression design.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in ['A','B']:
    U=np.asarray(W[name+'_fc1_w']); b=np.asarray(W[name+'_fc1_b'])
    V=np.asarray(W[name+'_fc2_w']); c=np.asarray(W[name+'_fc2_b'])
    Vc=V-V.mean(axis=0)
    print('\n',name)
    for n,x in [('U',U),('b',b),('V',V),('c',c)]:
        print(n,'range',x.min(),x.max(),'norm',np.linalg.norm(x))
    print('fc1 row norms',np.percentile(np.linalg.norm(U,axis=1),[0,10,25,50,75,90,100]))
    print('fc1 row sum',np.percentile(U.sum(axis=1),[0,10,25,50,75,90,100]))
    print('bias quantiles',np.percentile(b,[0,10,25,50,75,90,100]))
    print('nonpositive rows:',np.sum((U<=0).all(axis=1)&(b<=0)))
    print('nonnegative rows:',np.sum((U>=0).all(axis=1)&(b>=0)))
    print('positive fraction',np.percentile((U>0).mean(axis=1),[0,10,25,50,75,90,100]))
    imp=np.linalg.norm(U,axis=1)*np.linalg.norm(Vc,axis=0)
    print('contribution norms',np.percentile(imp,[0,10,25,50,75,90,100]))
    s=np.linalg.svd(U,compute_uv=False)
    print('U singular values',s[:25],s[-5:])
    print('low impact units',sum(imp<.1),sum(imp<.5),sum(imp<1))
for i in range(1,7):
    t=np.asarray(W[f'trunk_conv{i}_w'])
    b=np.asarray(W[f'trunk_conv{i}_b'])
    print('conv',i,'norm',np.linalg.norm(t),'bias',np.percentile(b,[0,25,50,75,100]))
np.savez('/work/source.npz',**{k:np.asarray(v) for k,v in W.items()})
