# WHY: Analyze sparsity, ranks, and gate-row signatures to identify weight-only hidden-coordinate reductions.
import numpy as np
D=np.load('/work/sources.npz')
for p in ['A','B']:
    wi,wh,bi,bh,v=[D[p+'_'+k] for k in ['W_ih','W_hh','b_ih','b_hh','V']]
    print('\nSOURCE',p)
    print('Wih singular',np.round(np.linalg.svd(wi,compute_uv=False),6))
    print('Whh singular',np.round(np.linalg.svd(wh,compute_uv=False),6))
    print('unit: input row norms r/z/n; recurrent row norms r/z/n; biases ih/hh r,z,n; output norm')
    for i in range(64):
        inds=np.array([i,i+64,i+128])
        print(i, np.round(np.linalg.norm(wi[inds],axis=1),4),
              np.round(np.linalg.norm(wh[inds],axis=1),4),
              np.round(bi[inds],4),np.round(bh[inds],4),round(np.linalg.norm(v[:,i]),4))
    for g in range(3):
        a=wh[g*64:(g+1)*64]
        rowsets={}
        for i in range(64):
            key=tuple(np.flatnonzero(a[i]))
            rowsets.setdefault(key,[]).append(i)
        print('gate',g,'support groups',rowsets)
