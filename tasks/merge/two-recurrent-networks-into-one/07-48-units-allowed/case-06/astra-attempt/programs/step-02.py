# WHY: Classify units from their gate weights and biases; this is weight-only structural analysis.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8)
    R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    print('\n',p,'unit: input norms rzn; recurrent norms rzn; input biases rzn; recurrent biases rzn')
    for i in range(64):
        print(i, np.round(np.linalg.norm(I[:,i],axis=1),3),np.round(np.linalg.norm(R[:,i],axis=1),3),
              np.round(bi[:,i],4), np.round(bh[:,i],4))
    for g in range(3):
        print('gate',g,'zero-input units',np.flatnonzero(np.max(np.abs(I[g]),axis=1)==0))
        print('gate',g,'zero-recurrent units',np.flatnonzero(np.max(np.abs(R[g]),axis=1)==0))
    print('input unique rows per gate',[len(np.unique(I[g],axis=0)) for g in range(3)])
