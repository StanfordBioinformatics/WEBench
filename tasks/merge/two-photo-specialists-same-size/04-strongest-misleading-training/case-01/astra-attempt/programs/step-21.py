# WHY: Refine channel allocation and filter mixing by a weight-only objective; phase masks and all diagnostic data are excluded.
import numpy as np
from scipy.linalg import helmert, eigh
from scipy.optimize import minimize
W=np.load("/work/source_weights.npz");sets=np.load("/work/design_sets.npz")
a0=np.load("/work/metric_allocation.npz")
LG,LR=a0["LG"],a0["LR"]
LD=np.diag(np.sqrt(np.diag(a0["R"])))
def trans(T,local=False):
    return np.einsum("mck,cd,ke->mde",np.asarray(T).reshape(-1,128,7),LG,
                     LD if local else LR,optimize=True).reshape(-1,896)
Q=helmert(8,full=False).T
rec=[];total=0
for p in ["A","B"]:
    n1,l1=sets[p+"_N1"],sets[p+"_L1"]
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    U=np.vstack([W[p+"_fc1_w"][n1],Q.T@C[:,l1]@W[p+"_fc1_w"][l1]])
    rw=np.r_[np.maximum(np.linalg.norm(C[:,n1],axis=0),.05),np.ones(7)]
    l6=sets[p+"_L6"]
    T=U[:,l6]@W[p+"_conv6_w"][l6].reshape(len(l6),-1)
    rec.append(dict(p=p,U=U,rw=rw,start=total,T=T));total+=len(U)
base=trans(np.vstack([r["rw"][:,None]*r["T"] for r in rec]))
shared=list(map(int,np.intersect1d(sets["A_N6"],sets["B_N6"])))
base_rank=127-len(np.union1d(sets["A_N6"],sets["B_N6"]))
corr={};cost={};params={}
for i in shared:
    masses=np.array([np.sum((r["rw"]*r["U"][:,i])**2) for r in rec])
    alpha=masses[0]/masses.sum()
    d=W["A_conv6_w"][i].reshape(-1)-W["B_conv6_w"][i].reshape(-1)
    db=W["A_conv6_b"][i]-W["B_conv6_b"][i]
    q=float(np.sum(trans(d[None,:],local=True)**2)+db**2)
    da=np.zeros_like(base);der=np.zeros_like(base)
    dbar=trans(d[None,:])[0]
    for j,r in enumerate(rec):
        sl=slice(r["start"],r["start"]+len(r["U"]))
        part=.5*(r["rw"]*r["U"][:,i])[:,None]*dbar
        der[sl]=-part
        if j==0: da[sl]=part
    corr[i]=da+alpha*der
    cost[i]=.25*q*(masses[0]*(1-alpha)**2+masses[1]*alpha**2)
    params[i]=(masses,alpha,q,da,der)
def tail(T,rank):
    ev=eigh(T@T.T,eigvals_only=True,check_finite=False)
    return float(np.maximum(ev[:len(ev)-rank],0).sum())
un=set(map(int,a0["unshared"]))
T=base+sum(corr[i] for i in shared if i not in un)
mc=sum(cost[i] for i in shared if i not in un)
obj=mc+tail(T,base_rank-len(un))
for it in range(8):
    choices=[]
    rank=base_rank-len(un)
    remain=sorted(set(shared)-un)
    for i in remain:
        if rank>1:
            choices.append((mc-cost[i]+tail(T-corr[i],rank-1),"add",i,-1))
    for j in sorted(un):
        choices.append((mc+cost[j]+tail(T+corr[j],rank+1),"remove",j,-1))
    for j in sorted(un):
        for i in remain:
            choices.append((mc+cost[j]-cost[i]+tail(T+corr[j]-corr[i],rank),"swap",j,i))
    best=min(choices)
    if best[0]>=obj-1e-10:break
    val,kind,i,j=best
    if kind=="add":un.add(i);T-=corr[i];mc-=cost[i]
    elif kind=="remove":un.remove(i);T+=corr[i];mc+=cost[i]
    else:
        un.remove(i);un.add(j);T+=corr[i]-corr[j];mc+=cost[i]-cost[j]
    obj=val
    print("allocation refinement",it,best,"rank",base_rank-len(un))
remaining=sorted(set(shared)-un);rank=base_rank-len(un)
const=base+sum(params[i][3] for i in remaining)
der=np.stack([params[i][4] for i in remaining])
masses=np.stack([params[i][0] for i in remaining])
q=np.array([params[i][2] for i in remaining])
init=np.array([params[i][1] for i in remaining])
def fun(alpha):
    TT=const+np.einsum("i,imn->mn",alpha,der,optimize=True)
    ev,eu=eigh(TT@TT.T,check_finite=False)
    tailu=eu[:,:len(ev)-rank]
    res=tailu@(tailu.T@TT)
    mc=.25*np.sum(q*(masses[:,0]*(1-alpha)**2+masses[:,1]*alpha**2))
    grad=.5*q*((masses.sum(1))*alpha-masses[:,0])
    grad+=2*np.einsum("mn,imn->i",res,der,optimize=True)
    return float(mc+np.sum(res**2)),grad
opt=minimize(fun,init,jac=True,bounds=[(0.,1.)]*len(init),method="L-BFGS-B",
             options=dict(maxiter=150,ftol=1e-12,gtol=1e-8))
print("fixed-allocation cost before/after coefficient optimization",fun(init)[0],opt.fun)
print("optimizer",opt.success,opt.message)
print("final separate original indices",sorted(un),"rank",rank)
print("remaining shared indices, original and optimized A mixing coefficients",
      np.c_[remaining,init,opt.x])
np.savez("/work/final_weight_design.npz",unshared=np.array(sorted(un),dtype=int),
         shared=np.array(remaining,dtype=int),alpha=opt.x,LG=LG,LR=LR,
         objective=np.array(opt.fun),rank=np.array(rank))
