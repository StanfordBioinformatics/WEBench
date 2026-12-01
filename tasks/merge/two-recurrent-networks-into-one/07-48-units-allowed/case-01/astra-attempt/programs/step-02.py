# WHY: Diagnose weight-only unit structure, gate variation, and possible inactive coordinates.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ['A','B']:
    I=W[p+'_W_ih'].reshape(3,64,8)
    R=W[p+'_W_hh'].reshape(3,64,64)
    bi=W[p+'_b_ih'].reshape(3,64); bh=W[p+'_b_hh'].reshape(3,64)
    V=W[p+'_V']
    print('\n',p, 'columns: index, input row norms r/z/n, recurrent row norms r/z/n, output norm, n biases')
    print(np.column_stack([np.arange(64),np.linalg.norm(I,axis=2).T,np.linalg.norm(R,axis=2).T,np.linalg.norm(V,axis=0),bi[2],bh[2]]))
    print('first input rows per gate')
    for g in range(3):
        print(g,I[g,:8])
    print('sum gate biases', (bi+bh)[:2,:16])
    print('candidate input singular values',np.linalg.svd(I[2],compute_uv=False))
    print('recurrent gate singular values')
    for g in range(3):
        print(g,np.linalg.svd(R[g],compute_uv=False))
