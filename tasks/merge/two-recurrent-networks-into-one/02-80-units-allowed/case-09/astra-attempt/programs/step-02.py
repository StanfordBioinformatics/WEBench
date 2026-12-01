# WHY: Identify input-driven, autonomous, repeated, and disconnected units from weights alone.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ['A','B']:
    wi=D[p+'_W_ih'].reshape(3,64,8); wh=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    v=D[p+'_V']
    print('\nSOURCE',p)
    print('unit | input norms r,z,n | recurrent row norms r,z,n | bi_n,bh_n | output norm')
    for i in range(64):
        print(i, np.round(np.linalg.norm(wi[:,i],axis=1),4),
              np.round(np.linalg.norm(wh[:,i],axis=1),4),
              np.round([bi[2,i],bh[2,i]],6),round(np.linalg.norm(v[:,i]),4))
    for g in range(3):
        print('gate',g,'zero recurrent rows',np.where(~np.any(wh[g],axis=1))[0],
             'zero columns',np.where(~np.any(wh[g],axis=0))[0])
    # Exact or near repeated exogenous parameters (including signed candidate symmetry).
    f=np.concatenate([wi[0],wi[1],wi[2],(bi+bh).T],axis=1)
    d=np.linalg.norm(f[:,None,:]-f[None,:,:],axis=2)
    np.fill_diagonal(d,np.inf)
    print('nearest exogenous distance',np.round(np.min(d,axis=1),6))
    print('nearest unit',np.argmin(d,axis=1))
