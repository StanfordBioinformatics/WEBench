# WHY: Examine gate structure and input-affine similarities using weights only.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8)
    R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64)
    bh=D[p+'_b_hh'].reshape(3,64)
    print('\nSOURCE',p)
    for g in range(3):
        print('gate',g, 'nonzero input rows',np.count_nonzero(I[g],axis=1))
        print('nonzero recurrent rows',np.count_nonzero(R[g],axis=1))
        print('input row norms',np.linalg.norm(I[g],axis=1))
        print('bias ih',bi[g]);print('bias hh',bh[g])
    # Similarity signature invariant to a sign reversal of the hidden unit.
    sig=np.concatenate([I[0],I[1],(bi[:2]+bh[:2]).T],axis=1)
    dist=np.linalg.norm(sig[:,None,:]-sig[None,:,:],axis=2)
    np.fill_diagonal(dist,np.inf)
    print('gate signature nearest distances',np.min(dist,axis=1))
    print('gate signature nearest units',np.argmin(dist,axis=1))
    print('first candidate input rows',I[2,:16])
