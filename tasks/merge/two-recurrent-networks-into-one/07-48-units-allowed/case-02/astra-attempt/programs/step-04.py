# WHY: Derive constant-gate linear operators from weights and inspect their spectra; no sequence is evaluated.
import numpy as np
from scipy.linalg import eig, svdvals
D=np.load('/work/sources.npz')
np.set_printoptions(precision=8,suppress=True,linewidth=180)
save={}
for p in ['A','B']:
    X=D[p+'_W_ih'].reshape(3,64,8)
    R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64)
    bh=D[p+'_b_hh'].reshape(3,64)
    nl=np.flatnonzero(np.any(X[0]!=0,axis=1))
    lin=np.flatnonzero(~np.any(X[0]!=0,axis=1))
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*X[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([R[:,nl][:,:,lin].reshape(45,49),D[p+'_V'][:,lin]],axis=0)
    vals,T=eig(M)
    print('\n',p,'nonlinear',nl,'linear',lin)
    print('linear-to-nonlinear feedback absent?',np.max(np.abs(R[:,lin][:,:,nl])))
    print('r,z ranges',r.min(),r.max(),z.min(),z.max())
    print('transition spectrum',vals[np.argsort(vals.real)])
    print('M singular values',svdvals(M))
    print('input and affine term',svdvals(np.column_stack([U,d])))
    print('readout singular values',svdvals(C))
    print('eigenbasis condition',np.linalg.cond(T))
    for k,a in [('nl',nl),('lin',lin),('r',r),('z',z),('M',M),('U',U),('d',d),('C',C)]:
        save[p+'_'+k]=a
np.savez('/work/linear_operators.npz',**save)
