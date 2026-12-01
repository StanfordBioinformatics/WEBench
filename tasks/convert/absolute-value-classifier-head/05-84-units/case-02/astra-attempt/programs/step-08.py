# WHY: Analyze only outputs and activations returned by EXECUTE.
import numpy as np
D=np.load('/work/source_arrays.npz'); G=np.load('/work/structure.npz')
P=np.load('/work/pass_1.npz')
print('saved keys',P.files)
Y=P['source__outputs']; H=P['source__hidden']; N=2.46139150146327
for k in (2,3):
    R=np.load(f'/work/pass_{k}.npz')
    key=[x for x in R.files if x.endswith('__outputs')][0]
    yh=R[key]
    err=np.sqrt(np.mean((yh-Y)**2,axis=1))/N
    print(key,'relative RMS',np.sqrt(np.mean(err**2)),
          'max',err.max(),'agreements',np.sum(yh.argmax(1)==Y.argmax(1)),
          'per-vector',np.round(err,5))
for group in ('positive','negative'):
    print(group)
    for i in G[group]:
        print(int(i),'range',H[:,i].min(),H[:,i].max(),'positive count',np.sum(H[:,i]>0))
print('extra-fold removal candidates')
for i in (35,113,94,72):
    print(i,'range',H[:,i].min(),H[:,i].max(),'positive count',np.sum(H[:,i]>0))
