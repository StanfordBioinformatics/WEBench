# WHY: Analyze sparsity, unit-level parameter scales, and duplicate affine input terms using weights only.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8); R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    print('\n',p)
    print('input nonzeros per gate/unit\n',np.count_nonzero(I,axis=2))
    print('recurrent nonzeros per gate/row\n',np.count_nonzero(R,axis=2))
    print('recurrent nonzeros per gate/column\n',np.count_nonzero(R,axis=1))
    print('unit input norms\n',np.linalg.norm(I,axis=2))
    print('bias_ih\n',bi,'\nbias_hh\n',bh)
    # Reset/update can combine their two biases; candidate retains separate biases.
    F=np.concatenate([I.transpose(1,0,2).reshape(64,-1),
                      (bi[:2]+bh[:2]).T,bi[2,:,None],bh[2,:,None]],axis=1)
    dist=np.linalg.norm(F[:,None,:]-F[None,:,:],axis=2); np.fill_diagonal(dist,np.inf)
    print('nearest affine-unit distances',dist.min(axis=1))
    print('nearest affine-unit indices',dist.argmin(axis=1))
    print('input rows first 16\n',I[:, :16])
