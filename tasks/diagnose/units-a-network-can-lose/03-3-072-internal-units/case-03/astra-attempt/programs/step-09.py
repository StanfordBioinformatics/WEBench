# WHY: Optimize geometric activation-region coverage, then intersect exact kink-preservation conditions.
import numpy as np, sys
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint, linprog
from scipy import sparse
def make_region(D,T,target,priority,time_limit=30,force=()):
    Z,Qn,Qa,L,U=[T[k] for k in ['Z','Qn','Qa','ZL','ZU']]
    N=len(Z);eps=2.**-16;X=sparse.csr_matrix(Z[:,:12]);I=sparse.eye(N);O=sparse.csr_matrix((N,N))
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
    cost=np.zeros(12+2*N)
    for i in np.flatnonzero(priority):
        cost[12+N+T['gid'][i]] += -1 if T['scales'][i]>0 else 1
    lb=np.r_[D['lo']+eps,np.zeros(2*N)];u=np.r_[D['hi']-eps,U,np.ones(N)]
    for i in force:
        a=12+N+T['gid'][i]
        lb[a]=u[a]=int(T['scales'][i]>0)
    res=milp(cost,integrality=np.r_[np.zeros(12+N),np.ones(N)],
             bounds=Bounds(lb,u),constraints=LinearConstraint(AA,lower,upper),
             options={'time_limit':time_limit,'mip_rel_gap':.03})
    print('region MILP',res.status,'witness',res.x is not None)
    if res.x is None:return None
    signs=np.rint(res.x[12+N:]).astype(bool)
    H=Qa+Qn[:,signs]@Z[signs]
    sg=1-2*signs.astype(int)
    Areg=np.c_[sg[:,None]*Z[:,:12],np.ones(N)]
    breg=-sg*Z[:,12]
    eye=np.eye(12)
    Alb=np.c_[np.r_[eye,-eye],np.ones(24)]
    blb=np.r_[D['hi'],-D['lo']]
    lp=linprog(np.r_[np.zeros(12),-1],A_ub=np.r_[Areg,Alb],b_ub=np.r_[breg,blb],
               A_eq=np.r_[H[target,:12],0][None,:],b_eq=[-H[target,12]],
               bounds=[(None,None)]*12+[(0,.1)],method='highs')
    margin=lp.x[-1] if lp.success else 0
    print('strict kink margin',margin)
    if margin<=1e-8:return None
    return dict(signs=signs,H=H,target=target,margin=margin)
'''
Path('/work/region_cert.py').write_text(code)
sys.path.insert(0,'/work')
from region_cert import make_region
from kink_cert import kink_screen
D=np.load('/work/source_arrays.npz');T=np.load('/work/canonical.npz')
K=np.load('/work/deletion_candidates.npz')
s=K['single'].copy();p=K['pair'].copy();covered=K['covered'].copy();regions=K['regions'].tolist()
E=np.rint(np.c_[D['W1'],D['b1']]*64).astype(np.int64)
C=np.rint(D['W2']*128).astype(np.int64)
for rid in [1,2,3]:
    R=make_region(D,T,0,s,time_limit=30)
    if R is None:break
    np.savez(f'/work/region{rid}.npz',**R)
    active=(T['scales']>0)==R['signs'][T['gid']]
    ss,pp,orig,exc=kink_screen(R['H'],active,0,E,C)
    assert orig.tolist()==[0]
    s&=ss;p&=pp;covered|=active;regions.append(rid)
    print('after region',rid,'remaining singles',s.sum(),'pairs',np.count_nonzero(np.triu(p,1)))
    if s.sum()<80:print('single candidates',np.flatnonzero(s).tolist())
    np.savez('/work/deletion_candidates.npz',single=s,pair=p,covered=covered,regions=np.array(regions))
