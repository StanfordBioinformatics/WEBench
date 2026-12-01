# WHY: Check algebraic sharing of the two linear systems and calculate joint balanced-truncation spectra from weights.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigvals
D=np.load('/work/linear_analysis.npz')
M=block_diag(D['A_M'],D['B_M'])
K=np.concatenate([D['A_K'],D['B_K']],axis=0)
C=block_diag(D['A_C'],D['B_C'])
R=K
for t in range(1,128):
    R=np.concatenate([K, M@R],axis=1)
O,s,_=np.linalg.svd(R,full_matrices=False)
print('Joint reachability singular values',s)
O=O[:,:16]
F=O.T@M@O; G=O.T@K; L=C@O
print('Reach subspace invariance residual',np.linalg.norm(M@O-O@F))
print('Input residual',np.linalg.norm(K-O@G))
print('Reduced eigenvalues',np.round(eigvals(F),9))
P=solve_discrete_lyapunov(F,G@G.T)
Q=solve_discrete_lyapunov(F.T,L.T@L)
chol=np.linalg.cholesky(P)
ev,U=np.linalg.eigh(chol.T@Q@chol)
ix=np.argsort(ev)[::-1]; ev=ev[ix]; U=U[:,ix]
hsv=np.sqrt(ev)
T=chol@U@np.diag(1/np.sqrt(hsv))
Ti=np.linalg.inv(T)
Fb=Ti@F@T; Gb=Ti@G; Lb=L@T
print('Joint Hankel singular values',hsv)
print('Truncated spectral radius',max(abs(eigvals(Fb[:14,:14]))))
print('P/Q residuals',np.linalg.norm(Ti@P@Ti.T-np.diag(hsv)),np.linalg.norm(T.T@Q@T-np.diag(hsv)))
print('Linear input-to-output Frobenius norms',np.linalg.norm(Lb,axis=0))
print('Balanced modes input row norms',np.linalg.norm(Gb,axis=1))
print('Coupling max',np.max(abs(O@T)),np.max(abs(Lb)))
print('Tail H-infinity bound',2*np.sum(hsv[14:]))
np.savez('/work/joint_reduction.npz',O=O,F=F,G=G,L=L,P=P,Q=Q,T=T,Ti=Ti,Fb=Fb,Gb=Gb,Lb=Lb,hsv=hsv)
