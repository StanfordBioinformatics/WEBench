# WHY: Identify constant-gate subsystems and their weight-derived linear dynamics.
import numpy as np
S=np.load('/work/sources.npz')
out={}
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for p in ['A','B']:
    wi=S[p+'_W_ih'].reshape(3,64,8)
    wh=S[p+'_W_hh'].reshape(3,64,64)
    bi=S[p+'_b_ih'].reshape(3,64)
    bh=S[p+'_b_hh'].reshape(3,64)
    lin=np.flatnonzero((np.linalg.norm(wi[:2],axis=(0,2))==0)&(np.linalg.norm(wh[:2],axis=(0,2))==0))
    non=np.setdiff1d(np.arange(64),lin)
    out[p+'_lin']=lin; out[p+'_non']=non
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    b=bi[2,lin]+r*bh[2,lin]
    D=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    d=(1-z)*b
    C=np.concatenate([wh[g][np.ix_(non,lin)] for g in range(3)]+[S[p+'_V'][:,lin]],axis=0)
    for k,a in [('r',r),('z',z),('b',b),('D',D),('U',U),('d',d),('C',C)]:
        out[p+'_'+k]=a
    print('\n',p,'lin',lin,'non',non)
    print('reset constants',r)
    print('update constants',z)
    print('combined candidate bias',b)
    print('linear input norms',np.linalg.norm(wi[2,lin],axis=0))
    print('linear-to-nonlinear-zero?',np.max(np.abs(wh[2][np.ix_(lin,non)])))
    print('D eigenvalues',np.linalg.eigvals(D))
    print('D singular values',np.linalg.svd(D,compute_uv=False))
    print('U singular values',np.linalg.svd(U,compute_uv=False))
    print('C singular values',np.linalg.svd(C,compute_uv=False))
    print('nonlinear recurrent block norm',np.linalg.norm(wh[:,non][:,:,non]))
    print('nonlinear input row norms',np.linalg.norm(wi[:,non],axis=2))
np.savez('/work/structure.npz',**out)
