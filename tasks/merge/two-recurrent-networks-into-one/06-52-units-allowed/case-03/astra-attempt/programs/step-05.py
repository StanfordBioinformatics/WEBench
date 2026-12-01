# WHY: Test joint algebraic reachability and construct a shared-state basis from weight-derived matrices.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load("/work/linear_parts.npz")
L=block_diag(D["A_L"],D["B_L"])
U=np.r_[D["A_U"],D["B_U"]]
d=np.r_[D["A_d"],D["B_d"]]
J=np.c_[U,d]
P=solve_discrete_lyapunov(L,J@J.T)
P=(P+P.T)/2
vals,S=np.linalg.eigh(P)
order=np.argsort(vals)[::-1]; vals=vals[order]; S=S[:,order]
np.set_printoptions(precision=10,suppress=True,linewidth=150)
print("joint reachability eigenvalues", vals)
for k in [16,20,24,32]:
    R=S[:,:k]
    print("rank",k,"input residual",np.linalg.norm(J-R@(R.T@J)),
          "invariance residual",np.linalg.norm(L@R-R@(R.T@L@R)))
R=S[:,:16]
M=R.T@L@R; N=R.T@U; e=R.T@d
print("shared state bounds via absolute powers")
# Bound the linear map for arbitrary |x|<=1; these are weight products, not input trajectories.
power=np.eye(16); bound=np.zeros(16); orig_bound=np.zeros(100)
for j in range(2000):
    bound += np.abs(power@N).sum(axis=1)+np.abs(power@e)
    orig_bound += np.abs(R@power@N).sum(axis=1)+np.abs(R@power@e)
    power=power@M
print("coordinate bound",bound)
print("original-state bound max",orig_bound[:50].max(),orig_bound[50:].max())
print("linear maps residual",np.linalg.norm(U-R@N),np.linalg.norm(d-R@e))
np.savez("/work/shared.npz",L=L,U=U,d=d,R=R,M=M,N=N,e=e,coordinate_bound=bound,original_bound=orig_bound)
