
import numpy as np,time
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix,hstack,vstack,eye,diags
def find_region(w,c,target,requirements=(),limit=75):
    R,A,D,L,U=[c[k] for k in ["R","A","D","L","U"]]
    n=len(R); eps=1/4096
    I=eye(n,format="csr");O=csr_matrix((n,n));Rx=csr_matrix(R[:,:12])
    M=vstack([
        hstack([Rx,-I,O]),
        hstack([csr_matrix((n,12)),I,-diags(U)]),
        hstack([-Rx,I,-diags(L)]),
        hstack([Rx,O,-diags(U+eps)]),
        hstack([-Rx,O,diags(eps-L)])
    ],format="csr")
    rhs=np.r_[-R[:,-1],np.zeros(n),R[:,-1]-L,-eps-R[:,-1],R[:,-1]-L]
    eq=np.r_[D[target,:12],A[target],np.zeros(n)][None,:]
    mat=vstack([M,csr_matrix(eq)],format="csr")
    lower=np.r_[np.full(len(rhs),-np.inf),-D[target,-1]]
    upper=np.r_[rhs,-D[target,-1]]
    boxlo=w["lo"]+eps*(w["hi"]-w["lo"]);boxhi=w["hi"]-eps*(w["hi"]-w["lo"])
    bl=np.r_[boxlo,np.zeros(2*n)];bu=np.r_[boxhi,U,np.ones(n)]
    for g,b in requirements:
        bl[12+n+g]=bu[12+n+g]=b
    start=time.time()
    res=milp(np.zeros(12+2*n),integrality=np.r_[np.zeros(12+n),np.ones(n)],
             bounds=Bounds(bl,bu),constraints=LinearConstraint(mat,lower,upper),
             options={"time_limit":limit})
    print("MILP target",target,"requirements",requirements,"status",res.status,
          "seconds",round(time.time()-start,2),flush=True)
    if res.x is None:return None
    branch=np.rint(res.x[12+n:]).astype(int)
    T=D+(A*branch[None,:])@R
    # Independently certify that target's hyperplane crosses the full-dimensional cell.
    from scipy.optimize import linprog
    signs=2*branch-1
    C=np.c_[-signs[:,None]*R[:,:12],np.ones(n)]
    cr=signs*R[:,-1]
    boxC=np.r_[np.c_[np.eye(12),np.ones(12)],np.c_[-np.eye(12),np.ones(12)]]
    cert=linprog(np.r_[np.zeros(12),-1.0],A_ub=np.r_[C,boxC],
                 b_ub=np.r_[cr,w["hi"],-w["lo"]],
                 A_eq=np.r_[T[target,:12],0][None,:],b_eq=[-T[target,-1]],
                 bounds=[(None,None)]*12+[(0,None)],method="highs")
    assert cert.success and cert.x[-1]>1e-8,(cert.message,cert.fun)
    print("interior crossing margin",cert.x[-1],flush=True)
    return dict(branch=branch,T=T,target=target)
