# WHY: Determine the shared controllable subspace, then derive additional
# directions from the cubic Taylor term of tanh and weight-only Gramians.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigh, qr
S=np.load('/work/sources.npz')
D=np.load('/work/linear_parts.npz')
L=block_diag(D['A_L'],D['B_L'])
G=np.vstack([np.c_[D[n+'_G'],D[n+'_d']] for n in ['A','B']])
P=solve_discrete_lyapunov(L,G@G.T)
P=(P+P.T)/2
v,U=eigh(P); v=v[::-1]; U=U[:,::-1]
print('joint controllability Gramian eigenvalues',v)
rank=np.count_nonzero(v>v[0]*1e-12)
Q=U[:,:rank]
print('rank',rank,'invariance residual',np.linalg.norm(L@Q-Q@(Q.T@L@Q)),
      'drive residual',np.linalg.norm(G-Q@(Q.T@G)))
# Candidate preactivation is K h + J [x; fictitious bias input].
Ks=[]; Js=[]; zs=[]; rs=[]
for n in ['A','B']:
    aux=D[n+'_aux']; r=D[n+'_r']; z=D[n+'_z']
    R=S[n+'_W_hh'].reshape(3,64,64); I=S[n+'_W_ih'].reshape(3,64,8)
    bi=S[n+'_b_ih'].reshape(3,64); bh=S[n+'_b_hh'].reshape(3,64)
    Ks.append(r[:,None]*R[2][np.ix_(aux,aux)])
    Js.append(np.c_[I[2,aux],bi[2,aux]+r*bh[2,aux]])
    zs.append(z); rs.append(r)
K=block_diag(*Ks); J=np.vstack(Js); z=np.concatenate(zs)
Ca=K@P@K.T+J@J.T
ca=np.diag(Ca)
# Algebraic contraction of the third-derivative tensor, using a Gaussian
# metric on weight-derived directions, not sampled activations.
E3=(ca[:,None]*Ca*ca[None,:]+(2/3)*Ca**3)
E3*=((1-z)[:,None]*(1-z)[None,:])
P3=solve_discrete_lyapunov(L,E3)
P3=(P3+P3.T)/2
N=np.eye(98)-Q@Q.T
v3,U3=eigh(N@P3@N); v3=v3[::-1]; U3=U3[:,::-1]
print('cubic spill Gramian eigenvalues',v3)
basis=np.c_[Q,U3[:,:42-rank]]
basis=np.linalg.qr(basis)[0]
_,_,piv=qr(basis.T,pivoting=True,mode='economic')
sel=np.sort(piv[:42])
T=np.linalg.solve(basis[sel].T,basis.T).T
print('selected rows',sel,'A/B counts',np.sum(sel<49),np.sum(sel>=49))
print('selected basis condition',np.linalg.cond(basis[sel]),'reconstruction max',np.abs(T).max())
print('linear invariance residual',np.linalg.norm((np.eye(98)-T@np.eye(98)[sel])@L@Q))
np.savez('/work/reduction.npz',L=L,G=G,P=P,Q=Q,K=K,J=J,z=z,
         P3=P3,basis=basis,sel=sel,T=T)
