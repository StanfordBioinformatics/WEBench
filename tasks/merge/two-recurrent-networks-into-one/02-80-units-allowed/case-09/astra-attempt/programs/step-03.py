# WHY: Derive constant-gate linearizations and model-reduction diagnostics from the source weights.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag
D=np.load('/work/sources.npz')
saved={}
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for p in ['A','B']:
    wi=D[p+'_W_ih'].reshape(3,64,8); wh=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    L=np.where((np.max(np.abs(wi[:2]),axis=(0,2))==0)&(np.max(np.abs(wh[:2]),axis=(0,2))==0))[0]
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*wh[2][np.ix_(L,L)]
    U=(1-z)[:,None]*wi[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([D[p+'_V'][:,L]]+[wh[g][np.ix_(N,L)] for g in range(3)])
    J=np.column_stack([U,d])
    P=solve_discrete_lyapunov(M,J@J.T)
    Q=solve_discrete_lyapunov(M.T,C.T@C)
    ep,up=np.linalg.eigh(P); sqp=up*np.sqrt(np.maximum(ep,0))
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(sqp.T@Q@sqp),0))[::-1]
    print('\n',p,'linear',L,'nonlinear',N)
    print('feedback from nonlinear to linear max',np.max(np.abs(wh[2][np.ix_(L,N)])))
    print('r range',r.min(),r.max(),'z range',z.min(),z.max())
    print('M norm',np.linalg.norm(M,2),'B norm',np.linalg.norm(U),'d norm',np.linalg.norm(d))
    print('M eigenvalues',np.linalg.eigvals(M))
    print('Hankel singular values',hsv)
    print('linear fixed bias state norm',np.linalg.norm(np.linalg.solve(np.eye(len(L))-M,d)))
    print('linear-to-output norm',np.linalg.norm(C[:4]),'linear-to-gates norm',np.linalg.norm(C[4:]))
    print('linear row candidate input sums',np.sort(np.sum(np.abs(wi[2,L]),axis=1)))
    for k,v in dict(L=L,N=N,r=r,z=z,M=M,U=U,d=d,C=C,P=P,Q=Q).items(): saved[p+'_'+k]=v
np.savez('/work/linear_parts.npz',**saved)
M=block_diag(saved['A_M'],saved['B_M'])
J=np.row_stack([np.column_stack([saved[p+'_U'],saved[p+'_d']]) for p in ['A','B']])
C=block_diag(saved['A_C'],saved['B_C'])
P=solve_discrete_lyapunov(M,J@J.T)
Q=solve_discrete_lyapunov(M.T,C.T@C)
ep,up=np.linalg.eigh(P); sqp=up*np.sqrt(np.maximum(ep,0))
hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(sqp.T@Q@sqp),0))[::-1]
print('\nCombined Hankel singular values',hsv)
np.savez('/work/combined_linear.npz',M=M,J=J,C=C,P=P,Q=Q,hsv=hsv)
