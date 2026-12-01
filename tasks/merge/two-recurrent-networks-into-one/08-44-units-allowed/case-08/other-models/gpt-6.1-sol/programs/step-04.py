# WHY: Analyze constant-gate blocks and their induced affine linear dynamics using weights, not trajectories.
import numpy as np
from scipy.linalg import eigvals
D=np.load('/work/sources.npz')
save={}
for p in ['A','B']:
    wi=D[p+'_W_ih'].reshape(3,64,8)
    wh=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    core=np.flatnonzero(np.linalg.norm(wi[0],axis=1)>1e-7)
    lin=np.setdiff1d(np.arange(64),core)
    save[p+'_core']=core; save[p+'_lin']=lin
    print('\n',p,'core',core,'linear',lin)
    print('linear reset/update W_ih max',np.max(np.abs(wi[:2,lin])))
    print('linear reset/update W_hh max',np.max(np.abs(wh[:2,lin])))
    print('linear candidate hh max by columns',np.max(np.abs(wh[2][np.ix_(lin,lin)])),
          np.max(np.abs(wh[2][np.ix_(lin,core)])))
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    a=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    b=(1-z)[:,None]*wi[2,lin]
    g=(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,core)]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    save[p+'_a']=a; save[p+'_b']=b; save[p+'_g']=g; save[p+'_d']=d
    print('constant gate ranges r,z',r.min(),r.max(),z.min(),z.max())
    print('affine drive max',np.max(np.abs(d)),'core drive norm',np.linalg.norm(g))
    for name,m in [('a',a),('b',b),('g',g),
                   ('core_from_linear',wh[:,core][:,:,lin].reshape(-1,len(lin))),
                   ('Vlinear',D[p+'_V'][:,lin])]:
        print(name,'sv',np.round(np.linalg.svd(m,compute_uv=False),8))
    e=eigvals(a)
    print('eigenvalues',np.round(e[np.argsort(-np.abs(e))],8))
np.savez('/work/blocks.npz',**save)
