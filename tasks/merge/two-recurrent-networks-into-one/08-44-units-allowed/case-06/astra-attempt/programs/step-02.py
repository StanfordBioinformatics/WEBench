# WHY: Identify structural blocks using only zero patterns and weight statistics.
import numpy as np
W=np.load('/work/sources.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ['A','B']:
    wi=W[p+'_W_ih'].reshape(3,64,8)
    wh=W[p+'_W_hh'].reshape(3,64,64)
    bi=W[p+'_b_ih'].reshape(3,64)
    bh=W[p+'_b_hh'].reshape(3,64)
    core=np.flatnonzero(np.any(wi[:2]!=0,axis=(0,2))|np.any(wh[:2]!=0,axis=(0,2)))
    rest=np.setdiff1d(np.arange(64),core)
    print('\n',p,'core',core,'rest',rest)
    print('core input norms by gate',np.linalg.norm(wi[:,core],axis=2))
    print('rest candidate input norms',np.linalg.norm(wi[2,rest],axis=1))
    print('rest biases [ir,hr,iz,hz,in,hn]')
    print(np.stack([bi[0,rest],bh[0,rest],bi[1,rest],bh[1,rest],bi[2,rest],bh[2,rest]],axis=1))
    for g in range(3):
        for inds in [(core,core),(core,rest),(rest,core),(rest,rest)]:
            m=wh[g][np.ix_(*inds)]
            print('gate',g,'block',len(inds[0]),len(inds[1]),'norm',np.linalg.norm(m),'max',np.max(np.abs(m)))
    print('rest W_in first 10',wi[2,rest[:10]])
    print('core V',W[p+'_V'][:,core])
    np.savez('/work/structure_'+p+'.npz',core=core,rest=rest)
