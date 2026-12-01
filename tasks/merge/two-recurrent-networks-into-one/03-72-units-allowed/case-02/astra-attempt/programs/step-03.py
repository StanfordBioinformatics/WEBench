# WHY: Analyze the linear operator obtained by replacing tanh(u) with u in
# constant-gate subsystems; no input sequence or network trajectory is evaluated.
import numpy as np
from scipy.linalg import eig, svdvals, solve_discrete_lyapunov
S=np.load('/work/sources.npz')
D={}
for name in ['A','B']:
    I=S[name+'_W_ih'].reshape(3,64,8)
    R=S[name+'_W_hh'].reshape(3,64,64)
    bi=S[name+'_b_ih'].reshape(3,64); bh=S[name+'_b_hh'].reshape(3,64)
    core=np.flatnonzero(np.any(I[0]!=0,axis=1))
    aux=np.setdiff1d(np.arange(64),core)
    r=(1+np.tanh((bi[0,aux]+bh[0,aux])/2))/2
    z=(1+np.tanh((bi[1,aux]+bh[1,aux])/2))/2
    L=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(aux,aux)]
    G=(1-z)[:,None]*I[2,aux]
    d=(1-z)*(bi[2,aux]+r*bh[2,aux])
    C=np.concatenate([R[g][np.ix_(core,aux)] for g in range(3)]+[S[name+'_V'][:,aux]])
    ev,U=eig(L)
    order=np.argsort(ev.real)
    print('\n',name,'L norm',np.linalg.norm(L),'G norm',np.linalg.norm(G),'d norm',np.linalg.norm(d))
    print('eigenvalues')
    print(ev[order])
    print('eigenvectors condition',np.linalg.cond(U))
    print('singular L',svdvals(L))
    P=solve_discrete_lyapunov(L,np.c_[G,d]@np.c_[G,d].T)
    Q=solve_discrete_lyapunov(L.T,C.T@C)
    hs=np.sqrt(np.maximum(0,np.linalg.eigvals(P@Q).real))
    print('Hankel singular values',np.sort(hs)[::-1])
    # Per-mode input and downstream weight norms, a weight-only relevance diagnostic.
    inp=np.linalg.solve(U,np.c_[G,d])
    out=C@U
    print('mode weights [real,imag,input_norm,downstream_norm,product]')
    for j in order:
        print(np.round([ev[j].real,ev[j].imag,np.linalg.norm(inp[j]),np.linalg.norm(out[:,j]),np.linalg.norm(inp[j])*np.linalg.norm(out[:,j])],7))
    for key,val in [('core',core),('aux',aux),('r',r),('z',z),('L',L),('G',G),('d',d),('C',C),('ev',ev),('U',U)]:
        D[name+'_'+key]=val
np.savez('/work/linear_parts.npz',**D)
