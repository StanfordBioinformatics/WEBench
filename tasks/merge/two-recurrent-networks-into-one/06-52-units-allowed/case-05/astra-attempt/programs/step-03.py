# WHY: Identify exact or signed duplicate input rows and sparse recurrent structure using only weights.
import numpy as np
S=np.load('/work/sources.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ['A','B']:
    I=S[p+'_W_ih'].reshape(3,64,8); R=S[p+'_W_hh'].reshape(3,64,64)
    bi=S[p+'_b_ih'].reshape(3,64); bh=S[p+'_b_hh'].reshape(3,64)
    print('\n',p)
    for j in range(64):
        f=np.r_[I[0,j],I[1,j],I[2,j]]
        sim=[]
        for k in range(j):
            if np.all(I[:2,j]==I[:2,k]):
                for sign in [1,-1]:
                    if np.all(I[2,j]==sign*I[2,k]): sim.append((k,sign))
        print(j,'Inorm',np.linalg.norm(I[:,j],axis=1).round(3),
              'Rnz',np.count_nonzero(R[:,j],axis=1),
              'bias',bi[:,j].round(3),bh[:,j].round(3),
              'V',S[p+'_V'][:,j].round(2),'sameI',sim[:12])
    print('input zero columns',np.count_nonzero(I,axis=(0,1)))
    print('recurrent column nz',np.count_nonzero(R,axis=(0,1)))
