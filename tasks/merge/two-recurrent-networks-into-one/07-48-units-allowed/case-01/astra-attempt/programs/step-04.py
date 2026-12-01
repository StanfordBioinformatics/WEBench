# WHY: Find a shared reachable subspace from weight products only and quantify its algebraic residuals.
import numpy as np
from scipy.linalg import block_diag
D=np.load('/work/linear_parts.npz')
M=block_diag(D['A_M'],D['B_M'])
K=np.vstack([D['A_K'],D['B_K']])
d=np.r_[D['A_d'],D['B_d']]
F=np.column_stack([K,d])
blocks=[]; P=F.copy()
for j in range(96):
    blocks.append(P); P=M@P
U,s,Vt=np.linalg.svd(np.concatenate(blocks,axis=1),full_matrices=False)
Q=U[:,:16]
L=Q.T@M@Q; J=Q.T@K; e=Q.T@d
print('joint reachable singular values:',s)
print('relative residuals: invariant, inputs, bias',
      np.linalg.norm(M@Q-Q@L)/np.linalg.norm(M@Q),
      np.linalg.norm(K-Q@J)/np.linalg.norm(K),
      np.linalg.norm(d-Q@e)/np.linalg.norm(d))
print('shared eigenvalues',np.sort_complex(np.linalg.eigvals(L)))
print('max reconstruction coefficient',np.max(np.abs(Q)))
# Conservative finite-horizon bounds for the linear approximation, over the entire input box.
for p,part in [('A',slice(0,48)),('B',slice(48,96))]:
    Mp=D[p+'_M']; Kp=D[p+'_K']; dp=D[p+'_d']; z=D[p+'_z']
    T=(Mp-np.diag(z))/(1-z)[:,None]
    J0=Kp/(1-z)[:,None]; e0=dp/(1-z)
    state_bound=np.zeros(48)
    cand_bound=np.sum(np.abs(J0),axis=1)+np.abs(e0)
    P=np.eye(48)
    for j in range(256):
        state_bound+=np.sum(np.abs(P@Kp),axis=1)+np.abs(P@dp)
        if j<255:
            cand_bound+=np.sum(np.abs(T@P@Kp),axis=1)+np.abs(T@P@dp)
        P=P@Mp
    print(p,'linearized uniform state-bound range',state_bound.min(),state_bound.max(),
          'candidate-bound range',cand_bound.min(),cand_bound.max())
np.savez('/work/shared_realization.npz',Q=Q,L=L,J=J,e=e,s=s)
