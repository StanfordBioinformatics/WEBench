# WHY: Identify constant-gate subsystems and inspect their weight-only dynamics.
import numpy as np
D=np.load('/work/sources.npz')
np.set_printoptions(precision=7,suppress=True,linewidth=160)
out={}
for p in ['A','B']:
    wi=D[p+'_W_ih'].reshape(3,64,8)
    wh=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64)
    bh=D[p+'_b_hh'].reshape(3,64)
    nl=np.flatnonzero(np.linalg.norm(wi[:2],axis=(0,2))+np.linalg.norm(wh[:2],axis=(0,2))>0)
    lin=np.setdiff1d(np.arange(64),nl)
    out[p+'_nl']=nl;out[p+'_lin']=lin
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    b=bi[2,lin]+r*bh[2,lin]
    print('\n',p,'nonlinear',nl,'constant gates',lin)
    print('r',r,'\nz',z,'\neffective candidate bias',b)
    print('candidate input',wi[2,lin])
    for rows,cols,label in [(lin,lin,'lin-lin'),(lin,nl,'lin-nl'),(nl,lin,'nl-lin'),(nl,nl,'nl-nl')]:
        sub=wh[2][np.ix_(rows,cols)]
        print(label,'norm',np.linalg.norm(sub),'nonzero',np.count_nonzero(sub),'shape',sub.shape)
    L=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    print('L eigenvalues',np.linalg.eigvals(L))
    print('L singular values',np.linalg.svd(L,compute_uv=False))
    print('input singular values',np.linalg.svd(U,compute_uv=False))
    print('bias norm',np.linalg.norm((1-z)*b))
    out[p+'_r']=r;out[p+'_z']=z;out[p+'_L']=L;out[p+'_U']=U;out[p+'_bias']=(1-z)*b
np.savez('/work/structure.npz',**out)
