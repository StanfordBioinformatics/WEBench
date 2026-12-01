
from parts import *
from scipy.linalg import solve_discrete_lyapunov as lyap
def mat(W):
 ab=[parts(W,s) for s in 'AB']
 F=block_diag(*[d['F'] for d in ab])
 G=np.vstack([d['G'][:,list(range(8))+[-1]] for d in ab])
 C=block_diag(*[d['C'] for d in ab])
 return F,G,C,ab
def core(W):
 F,G,C,ab=mat(W)
 k=lyap(F,G@G.T)
 e,u=np.linalg.eigh((k+k.T)/2)
 U=u[:,::-1][:,:16]
 return U.T@F@U,U.T@G,C@U,U,ab
