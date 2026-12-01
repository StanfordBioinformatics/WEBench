import numpy as np
names = ['A_W_ih','A_W_hh','A_b_ih','A_b_hh','A_V','A_c',
         'B_W_ih','B_W_hh','B_b_ih','B_b_hh','B_V','B_c']
for n in names:
    a = np.asarray(W[n])
    print(n, a.shape, 'absmax %.3g' % np.abs(a).max(),
          'nnz %.3f' % (np.mean(a!=0)), 'rank', np.linalg.matrix_rank(a) if a.ndim==2 else '-')
for net in 'AB':
    for part in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[net+'_'+part])
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print(net,part,'sv top',np.round(s[:12],4),'tail',np.round(s[-5:],6))
        else:
            print(net,part,'minmax',a.min(),a.max(),'norm',np.linalg.norm(a))
