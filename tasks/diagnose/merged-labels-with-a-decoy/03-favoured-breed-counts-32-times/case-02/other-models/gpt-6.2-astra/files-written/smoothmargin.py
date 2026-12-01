
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
def smoothprob(H,F,d,b,cap,U,slack,bcap=.025):
    # s=(g,1)/(sum(g)+1),  y=h/(sum(g)+1); include exact bias contribution.
    A=np.column_stack([H,d]); n,m=A.shape
    hi=np.r_[np.full(m-1,cap),min(bcap,cap)]
    # Spectral-slice inequalities on s[:128]. Constant and top modes are free.
    Proj=np.eye(m-1)-U@U.T
    P=np.column_stack([np.vstack([Proj,-Proj]),np.zeros(2*(m-1))])
    bound=np.full(2*(m-1),slack/(m-1))
    from scipy.optimize import linprog
    def mn(row):
        res=linprog(row,A_ub=P,b_ub=bound,A_eq=np.ones((1,m)),b_eq=[1.],bounds=list(zip(np.zeros(m),hi)),method='highs')
        assert res.success
        return res.fun
    L=np.array([mn(row) for row in A]); R=np.array([-mn(-row) for row in A])
    L-=1e-9; R+=1e-9
    # Variables s [m], y [n], indicator [n], margin
    N=m+2*n+1; ss=slice(0,m); yy=slice(m,m+n); ii=slice(m+n,m+2*n)
    ub=np.r_[hi,np.maximum(R,0),np.ones(n),np.inf]
    lb=np.r_[np.zeros(m),np.maximum(L,0),np.zeros(n),-np.inf]
    ub[m+n+np.where(R<0)[0]]=0; lb[m+n+np.where(L>0)[0]]=1
    C=np.zeros((1+3*n,N))
    C[0,ss]=1
    # y>=A s
    C[1:1+n,ss]=A; C[1:1+n,yy]=-np.eye(n)
    # y <= z-L*(1-ind)
    C[1+n:1+2*n,ss]=-A; C[1+n:1+2*n,yy]=np.eye(n); C[1+n:1+2*n,ii]=np.diag(-L)
    # y <= R*ind
    C[1+2*n:,yy]=np.eye(n); C[1+2*n:,ii]=-np.diag(R)
    chi=np.r_[1,np.zeros(n),-L,np.zeros(n)]; clo=np.r_[1,np.full(3*n,-np.inf)]
    C=np.vstack([C,np.column_stack([P,np.zeros((len(P),2*n+1))])])
    chi=np.r_[chi,bound]; clo=np.r_[clo,np.full(len(P),-np.inf)]
    base=LinearConstraint(csr_matrix(C),clo,chi)
    integ=np.r_[np.zeros(m+n),np.ones(n),0]; obj=np.zeros(N); obj[-1]=-1
    def solve(c,integer=False,limit=None,comp=None):
        others=[k for k in (range(len(b)) if comp is None else comp) if k!=c]
        con=np.zeros((len(others),N)); con[:,m-1]=b[others]-b[c]; con[:,yy]=F[others]-F[c]; con[:,-1]=1
        opts={'disp':False}
        if limit is not None: opts['time_limit']=limit
        res=milp(obj,integrality=integ if integer else None,bounds=Bounds(lb,ub),
                 constraints=[base,LinearConstraint(csr_matrix(con),-np.inf,0)],options=opts)
        if integer:
            lo=-res.fun if res.fun is not None else -np.inf
            du=getattr(res,'mip_dual_bound',None); up=-du if du is not None else np.inf
            return lo,up
        return -res.fun if res.success else np.nan
    return solve
