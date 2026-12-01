# WHY: Construct full-dimensional activation regions by LP branching, then derive symbolic coefficients.
# This does not evaluate the network at any selected input.
from pathlib import Path
Path("/work/region_analysis.py").write_text(r'''
import numpy as np, scipy.sparse as sp, time
from scipy.optimize import linprog
D=np.load("/work/weights.npz"); Q=np.load("/work/reduced.npz")
T=Q["T"]/16.
A1=np.c_[D["W1"],D["b1"]]
def intscale(a):
    for p in range(40):
        if np.all(a*2**p==np.rint(a*2**p)):
            return np.rint(a*2**p).astype(np.int64),p
    raise ValueError("not dyadic")
AI,pa=intscale(A1); CI,pc=intscale(D["W2"])
BI=np.rint(D["b2"]*2**(pa+pc)).astype(np.int64)
VI,pv=intscale(D["W3"][0])
assert np.all(BI/2.**(pa+pc)==D["b2"])

def make_region(seed, forced=None):
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(T))
    desired=rng.choice([-1,1],len(T))
    if forced is not None:
        g,s=forced
        order=np.r_[g,order[order!=g]]
        desired[g]=s
    norm=np.linalg.norm(T[:,:12],axis=1)
    # A common positive slack proves interior in both the box and every chosen halfspace.
    Ab=np.vstack([np.c_[np.eye(12),np.ones(12)],np.c_[-np.eye(12),np.ones(12)]])
    bb=np.r_[D["hi"],-D["lo"]]
    signs=np.zeros(len(T),dtype=np.int64)
    objective=np.r_[np.zeros(12),-1.]
    bounds=[(None,None)]*12+[(0,None)]
    for g in order:
        s=int(desired[g])
        row=np.r_[-s*T[g,:12],norm[g]]
        rhs=s*T[g,12]
        res=linprog(objective,A_ub=np.vstack([Ab,row]),b_ub=np.r_[bb,rhs],
                    bounds=bounds,method="highs")
        if not res.success or -res.fun<1e-8:
            s=-s
            row=np.r_[-s*T[g,:12],norm[g]]
            rhs=s*T[g,12]
            res=linprog(objective,A_ub=np.vstack([Ab,row]),b_ub=np.r_[bb,rhs],
                        bounds=bounds,method="highs")
        assert res.success and -res.fun>1e-8
        signs[g]=s
        Ab=np.vstack([Ab,row]);bb=np.r_[bb,rhs]
    mask=signs[Q["grp"]]==Q["sgn"]
    GI=CI@(mask[:,None]*AI)
    GI[:,12]+=BI
    regionA=-signs[:,None]*T[:,:12]
    regionb=signs*T[:,12]
    return dict(signs=signs,mask=mask,GI=GI,A=regionA,b=regionb,margin=-res.fun)

def extremum(reg,j,maximize=True):
    gi=reg["GI"][j]/2.**(pa+pc)
    res=linprog((-1 if maximize else 1)*gi[:12],
                A_ub=reg["A"],b_ub=reg["b"],
                bounds=list(zip(D["lo"],D["hi"])),method="highs")
    assert res.success,res.message
    return gi[12]+(-1 if maximize else 1)*res.fun

def unique_facet(reg,j):
    G=reg["GI"]; g=G[j]
    p=int(np.argmax(abs(g)))
    Z=g[p]*G-G[:,p,None]*g
    return np.flatnonzero(np.all(Z==0,axis=1)).tolist()==[j]

if __name__=="__main__":
    t=time.time()
    reg=make_region(202600)
    np.savez("/work/region_0.npz",**reg)
    print("region0 margin",reg["margin"],"active first units",sum(reg["mask"]))
    facets=[]
    for j in range(150):
        up=extremum(reg,j,True)
        if up>1e-6:
            low=extremum(reg,j,False)
            if low < -1e-6 and unique_facet(reg,j):
                facets.append((j,low,up))
                if len(facets)==4:break
    print("unique crossing second-layer facets",facets)
    print("seconds",time.time()-t)
''')
exec(compile(Path("/work/region_analysis.py").read_text(),"/work/region_analysis.py","exec"))
