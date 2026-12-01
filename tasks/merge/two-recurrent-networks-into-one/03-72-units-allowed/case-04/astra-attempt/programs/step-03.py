# WHY: Derive weight-only linear approximations for the autonomous constant-gate subsystems and inspect reducibility.
import numpy as np
from scipy.linalg import eigvals, solve_discrete_lyapunov, block_diag
D=np.load('/work/sources.npz')
save={}
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8)
    R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    L=np.flatnonzero(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    G=(1-z)[:,None]*I[2,L]
    q=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.vstack([R[g][np.ix_(N,L)] for g in range(3)]+[D[p+'_V'][:,L]])
    print(p,'linear:',L,'nonlinear:',N,'N->L max',np.abs(R[:,L][:,:,N]).max())
    print('F norm',np.linalg.norm(F),'G norm',np.linalg.norm(G),'q norm',np.linalg.norm(q),
          'candidate recurrent norm',np.linalg.norm(R[2][np.ix_(L,L)]))
    print('F eigenvalues',np.round(sorted(eigvals(F),key=lambda x:-abs(x)),7))
    print('q',q)
    print('G singular values',np.linalg.svd(G,compute_uv=False))
    P=solve_discrete_lyapunov(F,np.column_stack([G,q])@np.column_stack([G,q]).T)
    Q=solve_discrete_lyapunov(F.T,C.T@C)
    print('P eigenvalues',np.linalg.eigvalsh(P)[::-1])
    sp,up=np.linalg.eigh(P); Lp=up*np.sqrt(np.maximum(sp,0))[None,:]
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(Lp.T@Q@Lp),0))[::-1]
    print('Hankel singular values',hsv)
    for name,val in [('L',L),('N',N),('r',r),('z',z),('F',F),('G',G),('q',q),('C',C)]:
        save[p+'_'+name]=val
np.savez('/work/linear_parts.npz',**save)
