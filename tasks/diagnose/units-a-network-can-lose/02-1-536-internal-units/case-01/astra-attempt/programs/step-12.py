# WHY: Construct full-dimensional activation cells by global sign-feasibility LPs, without choosing or evaluating input points.
from pathlib import Path
Path("/work/greedy_region.py").write_text(r'''
import numpy as np,time
from scipy.optimize import linprog
def greedy_region(w,c,seed,requirements=()):
    R=c["R"];n=len(R);span=w["hi"]-w["lo"];width=c["U"]-c["L"]
    C=list(np.r_[np.c_[np.eye(12),span],np.c_[-np.eye(12),span]])
    rhs=list(np.r_[w["hi"],-w["lo"]])
    branch=np.full(n,-1,dtype=int)
    for g,b in requirements:
        s=2*b-1
        C.append(np.r_[-s*R[g,:12],width[g]]);rhs.append(s*R[g,-1]);branch[g]=b
    obj=np.r_[np.zeros(12),-1.]
    rng=np.random.default_rng(seed)
    for g in rng.permutation(n):
        if branch[g]>=0:continue
        prefer=int(rng.integers(2))
        for b in [prefer,1-prefer]:
            s=2*b-1;row=np.r_[-s*R[g,:12],width[g]];r=s*R[g,-1]
            res=linprog(obj,A_ub=np.array(C+[row]),b_ub=np.array(rhs+[r]),
                        bounds=[(None,None)]*12+[(0,0.5)],method="highs")
            if res.success and -res.fun>1e-8:
                branch[g]=b;C.append(row);rhs.append(r);break
        assert branch[g]>=0,"No full-dimensional branch"
    print("cell margin",float(-res.fun),flush=True)
    T=c["D"]+(c["A"]*branch[None,:])@R
    signs=2*branch-1
    mat=-signs[:,None]*R[:,:12];br=signs*R[:,-1]
    target=None
    order=np.r_[np.arange(30),rng.permutation(np.arange(30,768))]
    for j in order:
        lo=linprog(T[j,:12],A_ub=mat,b_ub=br,bounds=list(zip(w["lo"],w["hi"])),method="highs")
        hi=linprog(-T[j,:12],A_ub=mat,b_ub=br,bounds=list(zip(w["lo"],w["hi"])),method="highs")
        assert lo.success and hi.success
        lower=lo.fun+T[j,-1];upper=-hi.fun+T[j,-1]
        if lower<-1e-7 and upper>1e-7:
            target=int(j);print("crossing row",target,"range",lower,upper,flush=True);break
    if target is None:
        print("No crossing in cell",flush=True);return None
    return dict(branch=branch,T=T,target=target)
''')
import sys,numpy as np,time
sys.path.insert(0,"/work")
from greedy_region import greedy_region
from region_checks import analyze
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
state=dict(np.load("/work/candidate_state.npz"))
start=time.time()
reg=greedy_region(w,c,seed=1,requirements=[(192,1),(297,1),(199,0),(72,1)])
if reg is not None:
    np.savez("/work/region_g1.npz",**reg)
    state=analyze(w,c,reg,state)
    np.savez("/work/candidate_state.npz",**state)
print("seconds",time.time()-start)
