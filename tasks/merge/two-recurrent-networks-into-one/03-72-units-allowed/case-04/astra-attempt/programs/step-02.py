# WHY: Identify structural unit groups and weight-level equivalences that could support analytic compression.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8)
    R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    print('\nSOURCE',p)
    print("per-unit [r input-nnz, z input-nnz, n input-nnz, r rec-nnz, z rec-nnz, n rec-nnz]")
    print(np.column_stack([np.count_nonzero(I,axis=2).T,np.count_nonzero(R,axis=2).T]))
    for g in range(3):
        print('gate',g,'bias input:',bi[g], 'bias hidden:',bh[g])
        print('input first 12:',I[g,:12])
    # Input and bias fingerprints, allowing sign reversal of candidate rows.
    F=np.concatenate([I.reshape(3,64,8).transpose(1,0,2).reshape(64,24),
                      bi.T,bh.T],axis=1)
    ds=np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2); np.fill_diagonal(ds,np.inf)
    print('closest input+bias pairs:',sorted([(ds[i,j],i,j) for i in range(64) for j in range(i+1,64)])[:20])
    print('norms recurrent by gates',np.linalg.norm(R,axis=(1,2)))
