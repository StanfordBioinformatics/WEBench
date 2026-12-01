# WHY: Extract weight-derived constant-gate linear approximations and inspect their algebraic spectra/ranks.
import numpy as np
import scipy.linalg as la
S=np.load('/work/sources.npz')
np.set_printoptions(precision=7,suppress=True,linewidth=160)
D={}
for p in ['A','B']:
    I=S[p+'_W_ih'].reshape(3,64,8); R=S[p+'_W_hh'].reshape(3,64,64)
    bi=S[p+'_b_ih'].reshape(3,64); bh=S[p+'_b_hh'].reshape(3,64)
    lin=np.where((np.max(np.abs(I[:2]),axis=(0,2))==0)&
                 (np.max(np.abs(R[:2]),axis=(0,2))==0))[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(lin,lin)]
    G=(1-z)[:,None]*I[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.vstack([S[p+'_V'][:,lin], R[:,non][:,:,lin].reshape(-1,len(lin))])
    for k,v in dict(lin=lin,non=non,r=r,z=z,F=F,G=G,d=d,C=C).items():D[p+'_'+k]=v
    print('\n',p,'linear/nonlinear counts',len(lin),len(non))
    print('recurrent blocks norms: LL, NL, LN, NN',
          [np.linalg.norm(R[:,aa][:,:,bb]) for aa,bb in [(lin,lin),(non,lin),(lin,non),(non,non)]])
    print('r,z range',r.min(),r.max(),z.min(),z.max())
    print('F singulars',la.svdvals(F))
    print('F eigenvalues',la.eigvals(F))
    print('G singulars',la.svdvals(G), 'd norm',la.norm(d))
    print('C singulars',la.svdvals(C))
    Q=la.solve_discrete_lyapunov(F,np.column_stack([G,d])@np.column_stack([G,d]).T)
    print('controllability sqrt-eigs',np.sqrt(np.maximum(la.eigvalsh(Q),0))[::-1])
np.savez('/work/linear_parts.npz',**D)
