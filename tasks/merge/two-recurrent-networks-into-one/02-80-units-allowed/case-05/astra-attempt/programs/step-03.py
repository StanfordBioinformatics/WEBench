# WHY: Derive weight-only linear approximations of constant-gate blocks and inspect their spectra and input/output couplings.
import numpy as np, scipy.linalg as la
D=np.load('/work/sources.npz'); S={}
np.set_printoptions(precision=7,suppress=True,linewidth=160)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8); R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    lin=np.flatnonzero(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(lin,lin)]
    N=(1-z)[:,None]*I[2,lin]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([D[p+'_V'][:,lin],R[:,non][:,:,lin].reshape(-1,len(lin))])
    print('\n',p,'linear',lin,'nonlinear',non)
    print('linear<-nonlinear max',abs(R[2][np.ix_(lin,non)]).max())
    print('M norm',la.norm(M), 'M singular values',la.svdvals(M))
    ev=la.eigvals(M); ev=ev[np.argsort(ev.real)]
    print('eigenvalues',ev)
    print('N singular values',la.svdvals(N),'bias norm',la.norm(b))
    print('C singular values',la.svdvals(C))
    print('constant r/z ranges',r.min(),r.max(),z.min(),z.max())
    for k,v in dict(lin=lin,non=non,r=r,z=z,M=M,N=N,b=b,C=C).items(): S[p+'_'+k]=v
np.savez('/work/linear_analysis.npz',**S)
