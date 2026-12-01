# WHY: Analyze linearized constant-gate blocks using only matrix products and Lyapunov equations.
import numpy as np
import scipy.linalg as la
D=np.load('/work/sources.npz'); S=np.load('/work/structure.npz')
np.set_printoptions(precision=9,suppress=True,linewidth=160)
Cs=[]; Us=[]; Ls=[]
for p in ['A','B']:
    nl,lin=S[p+'_nl'],S[p+'_lin']
    wh=D[p+'_W_hh'].reshape(3,64,64)
    # All interfaces from the autonomous block: three gates and the output.
    C=np.concatenate([wh[g][np.ix_(nl,lin)] for g in range(3)]+[D[p+'_V'][:,lin]],axis=0)
    U=np.column_stack([S[p+'_U'],S[p+'_bias']])
    L=S[p+'_L']
    K=np.concatenate([np.linalg.matrix_power(L,t)@U for t in range(60)],axis=1)
    sv=np.linalg.svd(K,compute_uv=False)
    print(p,'reachability singular values',sv)
    Q=la.solve_discrete_lyapunov(L.T,C.T@C)
    P=la.solve_discrete_lyapunov(L,U@U.T)
    e,E=la.eigh(P); R=E*np.sqrt(np.maximum(e,0))
    hsv=np.sqrt(np.maximum(la.eigvalsh(R.T@Q@R),0))[::-1]
    print(p,'Hankel singular values',hsv)
    print(p,'C singular values',np.linalg.svd(C,compute_uv=False))
    Cs.append(C); Us.append(U); Ls.append(L)
L=la.block_diag(*Ls); U=np.vstack(Us); C=la.block_diag(*Cs)
K=np.concatenate([np.linalg.matrix_power(L,t)@U for t in range(100)],axis=1)
sv=np.linalg.svd(K,compute_uv=False)
print('JOINT reachability singular values',sv)
P=la.solve_discrete_lyapunov(L,U@U.T)
Q=la.solve_discrete_lyapunov(L.T,C.T@C)
e,E=la.eigh(P);R=E*np.sqrt(np.maximum(e,0))
print('JOINT Hankel singular values',np.sqrt(np.maximum(la.eigvalsh(R.T@Q@R),0))[::-1])
np.savez('/work/linear_joint.npz',L=L,U=U,C=C,P=P,Q=Q)
