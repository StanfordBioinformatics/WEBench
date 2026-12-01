# WHY: Compute global maxima for the ten special second-layer rows by exhaustive positive-ridge branch enumeration.
import numpy as np, scipy.sparse as sp, itertools, time
from scipy.optimize import linprog
z=np.load("/work/weights.npz"); q=np.load("/work/lp_basis.npz"); saved=np.load("/work/lp_bounds.npz"); bs=np.load("/work/basis.npz")
G=q["G"]; D=q["D"]; L=q["L"]; l=q["l"]; u=q["u"]; A=sp.load_npz("/work/lp_A.npz"); b=saved["b"]
m=len(l); bounds=list(zip(z["lo"],z["hi"]))+list(zip(np.zeros(m),u))
records=[]; witnesses=[]; starts=time.time()
for j in bs["special"]:
    pos=np.flatnonzero(D[j]>0); best=-np.inf; bestx=None; branchbounds=[]
    for pattern in itertools.product([0,1],repeat=len(pos)):
        eq=np.zeros((len(pos),12+m)); rhs=np.zeros(len(pos))
        for k,(g,active) in enumerate(zip(pos,pattern)):
            eq[k,12+g]=1
            if active: eq[k,:12]=-G[g,:12]; rhs[k]=G[g,-1]
        obj=np.r_[L[j,:12],D[j]]
        res=linprog(-obj,A_ub=A,b_ub=b,A_eq=sp.csr_matrix(eq) if len(pos) else None,
                    b_eq=rhs if len(pos) else None,bounds=bounds,method="highs")
        if res.success:
            value=-res.fun+L[j,-1]
            branchbounds.append(value)
            if value>best: best=value; bestx=res.x[:12]
        else:
            assert res.status==2, res.message
            branchbounds.append(-np.inf)
    records.append((int(j),len(pos),best))
    witnesses.append(bestx)
    print("row",j,"positive ridges",pos.tolist(),"max",best,"branches",np.round(branchbounds,9))
print("elapsed",time.time()-starts)
np.savez("/work/special_opt.npz",indices=bs["special"],maxima=np.array([v[2] for v in records]),witnesses=np.array(witnesses))
