# WHY: Locate structural blocks and constant gates using only tensor entries.
import numpy as np
S=np.load('/work/sources.npz')
for name in ['A','B']:
    I=S[name+'_W_ih'].reshape(3,64,8)
    R=S[name+'_W_hh'].reshape(3,64,64)
    bi=S[name+'_b_ih'].reshape(3,64)
    bh=S[name+'_b_hh'].reshape(3,64)
    print('\n',name)
    print('unit: input norms r,z,n; recurrent nonzeros r,z,n; recurrent norms r,z,n; Vnorm')
    for i in range(64):
        print(i, np.round(np.linalg.norm(I[:,i,:],axis=1),4),
              np.count_nonzero(R[:,i,:],axis=1),
              np.round(np.linalg.norm(R[:,i,:],axis=1),3),
              round(np.linalg.norm(S[name+'_V'][:,i]),3))
    for g in range(3):
        print('gate',g,'allzero input rows',np.flatnonzero(np.all(I[g]==0,axis=1)))
        print('gate',g,'allzero recurrent rows',np.flatnonzero(np.all(R[g]==0,axis=1)))
    core=np.flatnonzero(np.any(I[0]!=0,axis=1)|np.any(R[0]!=0,axis=1))
    aux=np.setdiff1d(np.arange(64),core)
    print('core',core,'aux',aux)
    if len(aux):
        print('aux constant r logits',np.round((bi+bh)[0,aux],7))
        print('aux constant z logits',np.round((bi+bh)[1,aux],7))
        print('aux input candidate singular values',np.linalg.svd(I[2,aux],compute_uv=False))
        print('aux-to-aux recurrent singular values',np.linalg.svd(R[2][np.ix_(aux,aux)],compute_uv=False))
        print('core-to-aux norms per gate',[np.linalg.norm(R[g][np.ix_(aux,core)]) for g in range(3)])
        print('aux-to-core norms per gate',[np.linalg.norm(R[g][np.ix_(core,aux)]) for g in range(3)])
