# WHY: Analyze weight-defined linear systems using Lyapunov equations and Krylov ranks; no input trajectories are evaluated.
import numpy as np
import scipy.linalg as la
S=np.load('/work/sources.npz')
systems={}
for p in ['A','B']:
    D=np.load('/work/structure_'+p+'.npz')
    M,U,d,L,N=[D[k] for k in ['M','U','d','L','N']]
    wh=S[p+'_W_hh']; V=S[p+'_V']
    C=np.vstack([wh[np.ix_(g*64+N,L)] for g in range(3)]+[V[:,L]])
    B=np.column_stack([U,d])
    P=la.solve_discrete_lyapunov(M,B@B.T)
    Q=la.solve_discrete_lyapunov(M.T,C.T@C)
    ep=np.linalg.eigvalsh(P); eq=np.linalg.eigvalsh(Q)
    print('\n',p)
    print('controllability eigenvalues',ep[::-1])
    print('observability eigenvalues',eq[::-1])
    def psqrt(X):
        v,t=la.eigh((X+X.T)/2)
        return t@np.diag(np.sqrt(np.maximum(v,0)))
    Rp=psqrt(P); Rq=psqrt(Q)
    hsv=la.svdvals(Rq.T@Rp)
    print('Hankel singular values',hsv)
    eigs,T=la.eig(M)
    Tb=la.solve(T,B); Ct=C@T
    print('modal eigenvalue, input strength, output strength, residue strength')
    idx=np.argsort(-abs(eigs))
    for j in idx:
        ins=np.linalg.norm(Tb[j]); outs=np.linalg.norm(Ct[:,j])
        print(np.round(eigs[j],6),round(ins,9),round(outs,6),round(ins*outs,8))
    systems[p]=(M,B,C)
    np.savez('/work/linear_'+p+'.npz',M=M,B=B,C=C,P=P,Q=Q)
A=systems['A']; B=systems['B']
M=la.block_diag(A[0],B[0]); U=np.vstack([A[1],B[1]]); C=la.block_diag(A[2],B[2])
P=la.solve_discrete_lyapunov(M,U@U.T); Q=la.solve_discrete_lyapunov(M.T,C.T@C)
ep,T=la.eigh((P+P.T)/2)
eq,F=la.eigh((Q+Q.T)/2)
hsv=la.svdvals((F*np.sqrt(np.maximum(eq,0))).T@(T*np.sqrt(np.maximum(ep,0))))
print('\nCOMBINED input Gramian spectrum',ep[::-1])
print('COMBINED Hankel spectrum',hsv)
np.savez('/work/linear_combined.npz',M=M,B=U,C=C,P=P,Q=Q,hsv=hsv)
