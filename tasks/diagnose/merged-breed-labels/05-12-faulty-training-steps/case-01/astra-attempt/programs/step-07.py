# WHY: Use low-rank weight-to-weight projections to estimate fc2 row offsets after removing shared learned head structure.
import numpy as np
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for mode in ['raw','rowcentered']:
    B=A if mode=='raw' else A-A.mean(1,keepdims=True)
    U,s,VT=np.linalg.svd(B,full_matrices=False)
    print('\nMODE',mode,'singular values',s[:16])
    one=np.ones(128)
    for r in [0,3,5,6,7,8,9,10,11,12,14,16,20,24,32,48]:
        q=one-U[:,:r]@(U[:,:r].T@one)
        offsets=V@q/(q@q)
        print('rank',r,'effective N',round(q@q,2),'offsets',offsets,'centered',offsets-offsets.mean())
print('\nRowcentered projection with fc2 common column component as nuisance:')
B=A-A.mean(1,keepdims=True)
U,s,VT=np.linalg.svd(B,full_matrices=False)
for r in [0,5,7,8,9,10,11,12,16,20]:
    Z=np.column_stack([U[:,:r],V.mean(0)])
    q=np.ones(128)-Z@np.linalg.lstsq(Z,np.ones(128),rcond=None)[0]
    off=V@q/(q@q)
    print(r,'effN',q@q,'off',off)
np.savez('/work/head_projection.npz',U=U,s=s)
