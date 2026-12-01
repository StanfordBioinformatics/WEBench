# WHY: Find an activation-region certificate intersecting a specified second-layer facet.
# Only the solver's discrete region assignment is used; no network is evaluated at its witness.
from pathlib import Path
p=Path("/work/region_analysis.py")
p.write_text(p.read_text()+r'''

def milp_region(facet=None,positive=None,forced=None,time_limit=90):
    from scipy.optimize import milp,Bounds,LinearConstraint
    n=len(T); l=np.load("/work/secondstructure.npz")["tl"]/16.
    u=np.load("/work/secondstructure.npz")["tu"]/16.
    eps=1/4096.
    tx=sp.csr_matrix(T[:,:12]); z=sp.csr_matrix((n,n)); eye=sp.eye(n)
    # h >= t; h <= u*d; h <= t-l*(1-d); strict signs according to d.
    mat=sp.vstack([
        sp.hstack([tx,-eye,z]),
        sp.hstack([sp.csr_matrix((n,12)),eye,-sp.diags(u)]),
        sp.hstack([-tx,eye,-sp.diags(l)]),
        sp.hstack([tx,z,-sp.diags(u+eps)]),
        sp.hstack([-tx,z,sp.diags(eps-l)])],format="csr")
    rhs=np.r_[-T[:,12],np.zeros(n),T[:,12]-l,-eps-T[:,12],T[:,12]-l]
    lbs=np.r_[D["lo"]+eps,np.zeros(n),np.zeros(n)]
    ubs=np.r_[D["hi"]-eps,u,np.ones(n)]
    if forced is not None:
        g,s=forced
        lbs[12+n+g]=ubs[12+n+g]=(s>0)
    con=[LinearConstraint(mat,np.full(len(rhs),-np.inf),rhs)]
    reduced=np.load("/work/lpdata.npz")
    if facet is not None or positive is not None:
        j=facet if facet is not None else positive
        row=np.r_[reduced["F"][j,:12],reduced["R"][j],np.zeros(n)]
        rhs2=-reduced["F"][j,12]
        con.append(LinearConstraint(sp.csr_matrix(row[None,:]),
                                   rhs2 if facet is not None else rhs2+1/64.,
                                   rhs2 if facet is not None else np.inf))
    res=milp(np.zeros(12+2*n),integrality=np.r_[np.zeros(12+n),np.ones(n)],
             bounds=Bounds(lbs,ubs),constraints=con,
             options={"time_limit":time_limit,"mip_rel_gap":0.0})
    if res.x is None:
        print("MILP",res.message,flush=True)
        return None
    signs=2*np.rint(res.x[12+n:]).astype(np.int64)-1
    mask=signs[Q["grp"]]==Q["sgn"]
    GI=CI@(mask[:,None]*AI);GI[:,12]+=BI
    regionA=-signs[:,None]*T[:,:12];regionb=signs*T[:,12]
    norm=np.linalg.norm(T[:,:12],axis=1)
    Ab=np.vstack([np.c_[regionA,norm],
                  np.c_[np.eye(12),np.ones(12)],np.c_[-np.eye(12),np.ones(12)]])
    bb=np.r_[regionb,D["hi"],-D["lo"]]
    interior=linprog(np.r_[np.zeros(12),-1.],A_ub=Ab,b_ub=bb,
                     bounds=[(None,None)]*12+[(0,None)],method="highs")
    assert interior.success and -interior.fun>1e-8
    return dict(signs=signs,mask=mask,GI=GI,A=regionA,b=regionb,margin=-interior.fun)
''')
import sys,importlib,time,numpy as np
sys.path.insert(0,"/work")
import region_analysis as ra
importlib.reload(ra)
t=time.time()
g=int(ra.Q["grp"][532]);s=int(ra.Q["sgn"][532])
reg=ra.milp_region(facet=295,forced=(g,s))
if reg is not None:
    state=ra.analyze_region(reg,5,295)
    print("532/993 pair remains",bool(state["pairs"][532,993]))
print("seconds",time.time()-t)
