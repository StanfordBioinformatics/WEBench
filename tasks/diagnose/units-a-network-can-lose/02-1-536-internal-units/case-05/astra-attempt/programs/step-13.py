# WHY: Resolve the two rare positive second-layer units by LP phase splitting under a positive-preactivation certificate, then exclude all remaining non-dead second-layer pairs.
import sys,numpy as np,json
from scipy import sparse
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from region_helpers import *
P=dict(np.load("/work/progress.npz"))
first,mixed,second,positive=[P[k] for k in ["first","mixed","second","positive"]]
n=int(P["ncells"]); data=json.load(open("/work/special_row_certificates.json"))
F,E=Q["F"],Q["E"]
for target in [372,649]:
    pos=np.flatnonzero(F[target]>0); neg=np.flatnonzero(F[target]<0); nh=len(neg)
    bits=np.array(max(data[str(target)]["branches"],key=lambda z:z[1])[0])
    signs=2*bits-1
    active=pos[bits==1]
    aff=E[target]+F[target,active]@T[active]
    phases=np.zeros(len(T),dtype=int); phases[pos]=signs
    zeroH=sparse.csr_matrix((24,nh))
    box=sparse.hstack([sparse.csr_matrix(np.vstack([np.eye(12),-np.eye(12)])),
                      zeroH,sparse.csr_matrix(np.r_[width,width,None][:24,None])],format="csr")
    epi=sparse.hstack([sparse.csr_matrix(T[neg,:12]),-sparse.eye(nh),sparse.csr_matrix((nh,1))],format="csr")
    positive_row=sparse.csr_matrix(np.r_[-aff[:12],-F[target,neg],0][None,:])
    base=sparse.vstack([box,epi,positive_row],format="csr")
    rhs=np.r_[hi,-lo,-T[neg,-1],aff[-1]-1.0]
    fixed_rows=[np.r_[-s*T[g,:12],np.zeros(nh),norm[g]] for g,s in zip(pos,signs)]
    fixed_rhs=[s*T[g,-1] for g,s in zip(pos,signs)]
    objective=np.r_[np.zeros(12+nh),-1.]
    bounds=[(None,None)]*12+[(0,None)]*nh+[(0,None)]
    for g in np.setdiff1d(np.arange(len(T)),pos):
        opts=[]
        for s in [-1,1]:
            row=np.r_[-s*T[g,:12],np.zeros(nh),norm[g]]
            mat=sparse.vstack([base,sparse.csr_matrix(np.array(fixed_rows+[row]))],format="csr")
            res=linprog(objective,A_ub=mat,b_ub=np.r_[rhs,fixed_rhs,s*T[g,-1]],bounds=bounds,method="highs")
            if res.success: opts.append((res.x[-1],s,row))
        assert opts
        margin,s,row=max(opts,key=lambda z:z[0])
        assert margin>1e-8
        phases[g]=s; fixed_rows.append(row); fixed_rhs.append(s*T[g,-1])
    mask=Q["sgn"]==phases[Q["gid"]]
    R=C@(A*mask[:,None]); R[:,-1]+=D["b2"]
    cell=dict(phases=phases,mask=mask,R=R,margin=margin)
    _,maxs=affine_bounds(cell,np.flatnonzero(~positive))
    update_second(second,positive,cell,maxs)
    cell.update(maxs=maxs,target=target)
    np.savez("/work/cell%d.npz"%n,**cell); n+=1
    print("target",target,"cell margin",margin,"target max",maxs[target],
          "unresolved",np.flatnonzero(~positive).tolist(),
          "remaining second pairs",np.count_nonzero(np.triu(second,1)),flush=True)
    np.savez("/work/progress.npz",first=first,mixed=mixed,second=second,positive=positive,ncells=n)
print("first-layer candidates",np.count_nonzero(first),"cross-layer first candidates",sum(mixed))
rr,cc=np.where(np.triu(second,1))
print("second-layer candidate pairs",list(zip(rr.tolist(),cc.tolist())))
