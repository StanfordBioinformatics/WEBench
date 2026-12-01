# WHY: Analyze sparsity, dependency components, and per-unit weight signatures only.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load('/work/sources.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for s in ['A','B']:
    I=D[s+'_W_ih'].reshape(3,64,8)
    R=D[s+'_W_hh'].reshape(3,64,64)
    bi=D[s+'_b_ih'].reshape(3,64); bh=D[s+'_b_hh'].reshape(3,64)
    adj=np.any(R!=0,axis=0)
    nc,lab=connected_components(adj,directed=True,connection='strong')
    print('\n',s, 'SCCs', [(i,list(np.where(lab==i)[0])) for i in range(nc)])
    print('unit | input norms r/z/n | rec row nonzeros | rec column norms | biases ih r/z/n | biases hh r/z/n')
    for j in range(64):
        print(j, np.linalg.norm(I[:,j],axis=1),np.count_nonzero(R[:,j],axis=1),
              np.round(np.linalg.norm(R[:,:,j],axis=1),3),bi[:,j],bh[:,j])
    print('Nonzero input indices',np.where(np.any(I!=0,axis=(0,2)))[0])
    print('recurrent singular values',np.linalg.svd(R.reshape(192,64),compute_uv=False))
    print('output singular values',np.linalg.svd(D[s+'_V'],compute_uv=False))
