# WHY: Find full activation regions intersecting each rare live unit's positive set, then test exact local proportionality needed for a silent second-layer pair.
import numpy as np, scipy.sparse as sp, itertools, sys,time
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from region_tools import *
opt=np.load("/work/special_opt.npz")
live_special=opt["indices"][opt["maxima"]>0]
m=len(G); D=B["D"]; L=B["L"]; u=B["u"]
epA=sp.hstack([sp.csr_matrix(G[:,:12]),-sp.eye(m)]).tocsr()
epb=-G[:,-1]
basebounds=list(zip(Z["lo"],Z["hi"]))+list(zip(np.zeros(m),u))
state=np.load("/work/candidates.npz")
live2=state["live2"].copy()
start=time.time()
for j in live_special:
    j=int(j); pos=np.flatnonzero(D[j]>0)
    best=-np.inf; pattern_best=None; eq_best=None; rhs_best=None
    for pattern in itertools.product([0,1],repeat=len(pos)):
        eq=np.zeros((len(pos),12+m)); rhs=np.zeros(len(pos))
        for k,(g,s) in enumerate(zip(pos,pattern)):
            eq[k,12+g]=1
            if s: eq[k,:12]=-G[g,:12]; rhs[k]=G[g,-1]
        res=linprog(-np.r_[L[j,:12],D[j]],A_ub=epA,b_ub=epb,
                    A_eq=sp.csr_matrix(eq) if len(pos) else None,
                    b_eq=rhs if len(pos) else None,bounds=basebounds,method="highs")
        if res.success and -res.fun+L[j,-1]>best:
            best=-res.fun+L[j,-1]; pattern_best=pattern; eq_best=eq; rhs_best=rhs
    assert best>1
    width=Z["hi"]-Z["lo"]
    A0=sp.vstack([
        sp.hstack([epA,sp.csr_matrix((m,1))]),
        sp.csr_matrix(np.r_[-L[j,:12],-D[j],0][None,:]),
        sp.hstack([sp.eye(12),sp.csr_matrix((12,m)),sp.csr_matrix(width[:,None])]),
        sp.hstack([-sp.eye(12),sp.csr_matrix((12,m)),sp.csr_matrix(width[:,None])])
    ]).tocsr()
    b0=np.r_[epb,L[j,-1]-1,Z["hi"],-Z["lo"]]
    eq0=sp.hstack([sp.csr_matrix(eq_best),sp.csr_matrix((len(pos),1))]).tocsr() if len(pos) else None
    rng=np.random.default_rng(9200+j); order=list(pos)+[g for g in rng.permutation(m) if g not in pos]
    pref=rng.choice([-1,1],m)
    for g,s in zip(pos,pattern_best): pref[g]=1 if s else -1
    signrows=[]; signrhs=[]; signs=np.zeros(m,int)
    c=np.r_[np.zeros(12+m),-1]
    margin=None
    for g in order:
        for s in [pref[g],-pref[g]]:
            ar=np.r_[-s*G[g,:12],np.abs(G[g,:12]).sum()]
            br=s*G[g,-1]
            small=np.array(signrows+[ar])
            extra=sp.hstack([sp.csr_matrix(small[:,:12]),sp.csr_matrix((len(small),m)),sp.csr_matrix(small[:,-1,None])])
            res=linprog(c,A_ub=sp.vstack([A0,extra]),b_ub=np.r_[b0,signrhs,br],
                        A_eq=eq0,b_eq=rhs_best if len(pos) else None,
                        bounds=basebounds+[(0,None)],method="highs")
            if res.success and res.x[-1]>1e-9:
                signs[g]=s; signrows.append(ar); signrhs.append(br); margin=res.x[-1]
                break
        else: raise RuntimeError(("positive-region split failed",j,g))
    active=signs[R["gid"]]*np.sign(R["factors"])>0
    H=F64*active[:,None]; Q=V128@H; Q[:,-1]+=b8192
    key=canonical(Q[j])
    same=[k for k in range(n) if canonical(Q[k])==key]
    assert same==[j], (j,same)
    aa,bb=region_constraints(signs)
    rr=linprog(-Q[j,:12]/8192,A_ub=aa,b_ub=bb,bounds=list(zip(Z["lo"],Z["hi"])),method="highs")
    max_on_cell=-rr.fun+Q[j,-1]/8192
    assert rr.success and max_on_cell>1
    live2[j]=True
    np.savez(f"/work/positive_region_{j}.npz",signs=signs,active=active,H=H,Q=Q,margin=margin,
             target=j,max_on_cell=max_on_cell,positive_pattern=pattern_best)
    print("row",j,"max",best,"region margin",margin,"max on region",max_on_cell,"matching forms",same,flush=True)
np.savez("/work/candidates.npz",single=state["single"],pairs=state["pairs"],live2=live2,
         covered1=state["covered1"],regions=state["regions"])
print("elapsed",time.time()-start)
print("unproven second live",np.flatnonzero(~live2).tolist())
