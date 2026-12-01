# WHY: Find a whole activation region containing a genuine output kink using a global MILP feasibility certificate.
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint, linprog
from scipy import sparse
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz')
Z,Qn,Qa,L,U=[T[k] for k in ['Z','Qn','Qa','ZL','ZU']]
N=len(Z); n=12+2*N; eps=2.**-16; target=0
X=sparse.csr_matrix(Z[:,:12]);I=sparse.eye(N); O=sparse.csr_matrix((N,N))
M=sparse.vstack([
    sparse.hstack([X,-I,O]),
    sparse.hstack([sparse.csr_matrix((N,12)),I,-sparse.diags(U)]),
    sparse.hstack([-X,I,-sparse.diags(L)]),
    sparse.hstack([X,O,-sparse.diags(U+eps)]),
    sparse.hstack([-X,O,sparse.diags(eps-L)])
],format='csr')
ub=np.r_[-Z[:,12],np.zeros(N),Z[:,12]-L,-eps-Z[:,12],-L+Z[:,12]]
q=sparse.csr_matrix(np.r_[Qa[target,:12],Qn[target],np.zeros(N)][None,:])
AA=sparse.vstack([M,q],format='csr')
lower=np.r_[np.full(len(ub),-np.inf),-Qa[target,12]]
upper=np.r_[ub,-Qa[target,12]]
res=milp(np.zeros(n),integrality=np.r_[np.zeros(12+N),np.ones(N)],
         bounds=Bounds(np.r_[D['lo']+eps,np.zeros(2*N)],np.r_[D['hi']-eps,U,np.ones(N)]),
         constraints=LinearConstraint(AA,lower,upper),
         options={'time_limit':90,'mip_rel_gap':0.01})
print('MILP status',res.status,res.message,'witness found',res.x is not None)
if res.x is not None:
    signs=np.rint(res.x[12+N:]).astype(bool)
    # Symbolic affine coefficients throughout the entire first-layer cell.
    H=Qa+Qn[:,signs]@Z[signs]
    sg=1-2*signs.astype(int)
    # Certify the target hyperplane intersects the strict interior of that cell and the box.
    Areg=np.c_[sg[:,None]*Z[:,:12],np.ones(N)]
    breg=-sg*Z[:,12]
    eye=np.eye(12)
    Alb=np.c_[np.r_[eye,-eye],np.ones(24)]
    blb=np.r_[D['hi'],-D['lo']]
    lp=linprog(np.r_[np.zeros(12),-1],A_ub=np.r_[Areg,Alb],b_ub=np.r_[breg,blb],
               A_eq=np.r_[H[target,:12],0][None,:],b_eq=[-H[target,12]],
               bounds=[(None,None)]*12+[(0,.1)],method='highs')
    print('strict-cell/kink margin',lp.x[-1] if lp.success else None)
    np.savez('/work/region0.npz',signs=signs,H=H,target=target,margin=lp.x[-1] if lp.success else 0)
