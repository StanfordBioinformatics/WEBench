# WHY: Derive weight-only linear subsystem coefficients for constant-gate units; inspect invariant subspaces and coupling.
import numpy as np
from scipy.linalg import svdvals
np.set_printoptions(precision=7,suppress=True,linewidth=160)
save={}
for p in ['A','B']:
    I=W[p+'_W_ih'].reshape(3,64,8); R=W[p+'_W_hh'].reshape(3,64,64)
    bi=W[p+'_b_ih'].reshape(3,64); bh=W[p+'_b_hh'].reshape(3,64)
    active=np.flatnonzero(np.linalg.norm(I[:2],axis=(0,2))+np.linalg.norm(R[:2],axis=(0,2))>0)
    lin=np.setdiff1d(np.arange(64),active)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(lin,lin)]
    K=(1-z)[:,None]*I[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    N=((1-z)*r)[:,None]*R[2][np.ix_(lin,active)]
    C=np.concatenate([R[g][np.ix_(active,lin)] for g in range(3)]+[W[p+'_V'][:,lin]])
    print('\n',p,'active',active,'lin count',len(lin))
    print('N coupling norms',np.linalg.norm(N),np.max(np.abs(N)))
    print('M singular values',svdvals(M))
    print('M eigenvalues',np.sort_complex(np.linalg.eigvals(M)))
    print('K svs',svdvals(K),'d norm',np.linalg.norm(d))
    # Block Krylov matrices involve only weight-derived linear coefficients, not input sequences.
    F=np.column_stack([K,d,N])
    ctrl=[]; Q=F.copy()
    for j in range(48):
        ctrl.append(Q); Q=M@Q
    print('linear controllability svs',svdvals(np.concatenate(ctrl,axis=1)))
    print('C svs',svdvals(C))
    for name,a in [('lin',lin),('active',active),('r',r),('z',z),('M',M),('K',K),('d',d),('N',N),('C',C)]:
        save[p+'_'+name]=a
np.savez('/work/linear_parts.npz',**save)
