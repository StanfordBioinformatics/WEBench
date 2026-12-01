# WHY: Test shared reachability using only linearized weight matrices, and compute input-domain bounds from those matrices.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
np.set_printoptions(precision=9,suppress=False,linewidth=150)
a=dict(np.load('/work/linear_A.npz')); b=dict(np.load('/work/linear_B.npz'))
F=block_diag(a['F'],b['F'])
G=np.vstack([a['G'],b['G']]); bias=np.r_[a['b'],b['b']]
J=np.column_stack([G,bias])
P=solve_discrete_lyapunov(F,J@J.T)
ev,U=np.linalg.eigh((P+P.T)/2)
print('joint reachability eigenvalues',ev[::-1])
for rank in [16,20,24,32,42]:
    R=U[:,-rank:]
    print('rank',rank,'relative drive residual',np.linalg.norm(J-R@(R.T@J))/np.linalg.norm(J),
          'invariance residual',np.linalg.norm(F@R-R@(R.T@F@R)))
np.savez('/work/joint_linear.npz',F=F,G=G,b=bias,P=P,U=U[:,::-1],eigenvalues=ev[::-1])
for p,d in [('A',a),('B',b)]:
    F=d['F']; J=np.column_stack([d['G'],d['b']])
    # Componentwise induced bound for the linear approximation over all |inputs| <= 1.
    term=J.copy(); bounds=np.zeros(F.shape[0])
    for k in range(2000):
        bounds+=np.sum(np.abs(term),axis=1)
        term=F@term
    print(p,'linear domain-bound range',bounds.min(),bounds.max(),'norm',np.linalg.norm(bounds),
          'tail-matrix norm',np.linalg.norm(term))
    print('candidate argument bound from linear model',
          np.max((bounds+d['z']*(bounds))/(1-d['z'])))
