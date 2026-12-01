# WHY: Identify structural unit classes and repeated weight rows using weights only.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ['A','B']:
    X=D[p+'_W_ih'].reshape(3,64,8)
    R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64)
    bh=D[p+'_b_hh'].reshape(3,64)
    V=D[p+'_V']
    print('\nSOURCE',p)
    print('unit: input row norms | recurrent row norms | bias ih | bias hh | output norm')
    for i in range(64):
        print(i,np.round(np.linalg.norm(X[:,i],axis=1),3),
              np.round(np.linalg.norm(R[:,i],axis=1),3),
              np.round(bi[:,i],3),np.round(bh[:,i],3),round(np.linalg.norm(V[:,i]),3))
    for g in range(3):
        print('gate',g,'nonzero input units',np.flatnonzero(np.any(X[g]!=0,axis=1)))
        print('recurrent nonzeros per row',np.count_nonzero(R[g],axis=1))
    F=np.concatenate([X.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    dist=np.linalg.norm(F[:,None]-F[None,:],axis=-1)
    np.fill_diagonal(dist,np.inf)
    print('nearest input/bias row distances',np.round(dist.min(axis=1),6))
    print('nearest partners',dist.argmin(axis=1))
