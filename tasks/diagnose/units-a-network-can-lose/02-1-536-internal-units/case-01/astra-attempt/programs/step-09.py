# WHY: Find a full-dimensional first-layer activation region intersected by a second-layer zero surface, using a global MILP.
import numpy as np,time
from scipy.optimize import milp,Bounds,LinearConstraint,linprog
from scipy.sparse import csr_matrix,hstack,vstack,eye
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
R,A,D,L,U=[c[k] for k in ["R","A","D","L","U"]]
n=len(R); nx=12; eps=1/4096
I=eye(n,format="csr"); O=csr_matrix((n,n)); Rx=csr_matrix(R[:,:12])
# Variables: x, canonical hinge values r, binary branch selectors d.
M=vstack([
    hstack([Rx,-I,O]),
    hstack([csr_matrix((n,nx)),I,-csr_matrix(np.diag(U))]),
    hstack([-Rx,I,-csr_matrix(np.diag(L))]),
    hstack([Rx,O,-csr_matrix(np.diag(U+eps))]),
    hstack([-Rx,O,csr_matrix(np.diag(eps-L))])
],format="csr")
rhs=np.r_[-R[:,-1],np.zeros(n),R[:,-1]-L,-eps-R[:,-1],R[:,-1]-L]
target=0
eq=np.r_[D[target,:12],A[target],np.zeros(n)][None,:]
mat=vstack([M,csr_matrix(eq)],format="csr")
lb=np.r_[np.full(len(rhs),-np.inf),-D[target,-1]]
ub=np.r_[rhs,-D[target,-1]]
boxlo=w["lo"]+eps*(w["hi"]-w["lo"]);boxhi=w["hi"]-eps*(w["hi"]-w["lo"])
start=time.time()
res=milp(np.zeros(nx+2*n),integrality=np.r_[np.zeros(nx+n),np.ones(n)],
         bounds=Bounds(np.r_[boxlo,np.zeros(2*n)],np.r_[boxhi,U,np.ones(n)]),
         constraints=LinearConstraint(mat,lb,ub),options={"time_limit":90})
print("MILP status",res.status,res.message,"time",time.time()-start)
if res.x is not None:
    branch=np.rint(res.x[nx+n:]).astype(int)
    # Symbolic affine coefficient vectors on this entire activation region.
    T=D+(A*branch[None,:])@R
    signs=2*branch-1
    C=-signs[:,None]*R[:,:12]; cr=signs*R[:,-1]
    mn=linprog(T[target,:12],A_ub=C,b_ub=cr,bounds=list(zip(w["lo"],w["hi"])),method="highs")
    mx=linprog(-T[target,:12],A_ub=C,b_ub=cr,bounds=list(zip(w["lo"],w["hi"])),method="highs")
    print("target range on region",mn.fun+T[target,-1],-mx.fun+T[target,-1])
    print("branches",np.sum(branch),"first active",np.sum(np.where(c["scale"]>0,branch[c["inds"]],1-branch[c["inds"]])))
    np.savez("/work/region0.npz",branch=branch,T=T,target=target)
