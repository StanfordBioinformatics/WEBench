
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


def facet_deletion_filter(reg,j):
    # An exact modular hash is a necessary test for affine hyperplane equality.
    # Hash collisions only retain extra candidates; they cannot exclude a genuine equality.
    G=reg["GI"];g=G[j];pivot=int(np.argmax(abs(g)))
    rng=np.random.default_rng(99173)
    h=rng.integers(0,2**63,size=13,dtype=np.uint64)*np.uint64(2)+np.uint64(1)
    gu=g.astype(np.uint64); au=AI.astype(np.uint64);GU=G.astype(np.uint64)
    gh=(gu*h).sum(dtype=np.uint64)
    ah=(au*h).sum(axis=1,dtype=np.uint64)
    qah=ah*gu[pivot]-au[:,pivot]*gh
    qah=qah*reg["mask"].astype(np.uint64)
    qgh=(GU*h).sum(axis=1,dtype=np.uint64)*gu[pivot]-GU[:,pivot]*gh
    single_extra=np.zeros(1536,bool)
    pair_extra=np.zeros((1536,1536),bool)
    crossmatches=0
    for k in range(1536):
        if k==j:continue
        vals=CI[k].astype(np.uint64)*qah
        target=qgh[k]
        single_extra |= (vals==target)
        order=np.argsort(vals);sv=vals[order]
        wanted=target-vals
        left=np.searchsorted(sv,wanted,side="left")
        right=np.searchsorted(sv,wanted,side="right")
        hit=np.flatnonzero(left<right)
        for i in hit:
            js=order[left[i]:right[i]]
            pair_extra[i,js]=True
            crossmatches+=len(js)
    own=CI[j].astype(np.uint64)*qah
    allowed=(own[:,None]+own[None,:]==0)|pair_extra
    np.fill_diagonal(allowed,False)
    singles_allowed=(own==0)|single_extra
    return allowed,~singles_allowed,crossmatches

def load_status():
    path="/work/proof_status.npz"
    if __import__("os").path.exists(path):
        return {k:v for k,v in np.load(path).items()}
    pairs=np.ones((1536,1536),bool);np.fill_diagonal(pairs,False)
    return dict(pairs=pairs,mixed_ruled=np.zeros(1536,bool),
                second_ruled=np.zeros(1536,bool),first_covered=np.zeros(1536,bool))

def analyze_region(reg,number,forced_facet=None):
    state=load_status(); t=time.time()
    weighted=VI[:,None]*reg["GI"]
    table={r.tobytes():i for i,r in enumerate(weighted)}
    unique_pair=np.array([(-r).tobytes() not in table for r in weighted])
    known=np.array([510,799,844,911,1091,1213,263,1129])
    test=~state["second_ruled"];test[known]=False
    uppers={}
    for j in np.flatnonzero(test & unique_pair):
        val=extremum(reg,j,True);uppers[int(j)]=val
        if val>1e-6:state["second_ruled"][j]=True
    candidates=([forced_facet] if forced_facet is not None else
                [j for j,_ in sorted(uppers.items(),key=lambda kv:abs(kv[1])) if uppers[j]>1e-6])
    facet=None
    for j in candidates:
        up=uppers.get(j)
        if up is None:up=extremum(reg,j,True)
        if up<=1e-6:continue
        low=extremum(reg,j,False)
        if low < -1e-6 and unique_facet(reg,j):
            facet=(j,low,up);break
    if facet is None:
        for j in range(1536):
            up=extremum(reg,j,True)
            if up>1e-6:
                low=extremum(reg,j,False)
                if low < -1e-6 and unique_facet(reg,j):
                    facet=(j,low,up);break
    if facet:
        allowed,ruled,extra=facet_deletion_filter(reg,facet[0])
        state["pairs"] &= allowed
        state["mixed_ruled"] |= ruled
    else:extra=-1
    state["first_covered"]|=reg["mask"]
    np.savez("/work/proof_status.npz",**state)
    np.savez(f"/work/region_{number}.npz",**reg)
    print("region",number,"margin",reg["margin"],"facet",facet,"cross hash matches",extra,
          "remaining first pairs",np.count_nonzero(np.triu(state["pairs"],1)),
          "mixed/single first unruled",sum(~state["mixed_ruled"]),
          "second unruled",sum(~state["second_ruled"]),"seconds",time.time()-t,flush=True)
    return state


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


def region_box(reg):
    lo=[];hi=[]
    for t in np.eye(12):
        low=linprog(t,A_ub=reg["A"],b_ub=reg["b"],
                    bounds=list(zip(D["lo"],D["hi"])),method="highs")
        up=linprog(-t,A_ub=reg["A"],b_ub=reg["b"],
                   bounds=list(zip(D["lo"],D["hi"])),method="highs")
        assert low.success and up.success
        lo.append(low.fun-1e-7);hi.append(-up.fun+1e-7)
    return np.array(lo),np.array(hi)

def analyze_region(reg,number,forced_facet=None):
    state=load_status(); start=time.time()
    weighted=VI[:,None]*reg["GI"]
    table={r.tobytes():i for i,r in enumerate(weighted)}
    unique_pair=np.array([(-r).tobytes() not in table for r in weighted])
    known=np.array([510,799,844,911,1091,1213,263,1129])
    test=~state["second_ruled"];test[known]=False
    lo,hi=region_box(reg)
    G=reg["GI"]/2.**(pa+pc)
    lower=np.maximum(G[:,:12],0)@lo+np.minimum(G[:,:12],0)@hi+G[:,12]
    upper=np.maximum(G[:,:12],0)@hi+np.minimum(G[:,:12],0)@lo+G[:,12]
    uppers={}
    for j in np.flatnonzero(test & unique_pair & (upper>0)):
        val=extremum(reg,j,True);uppers[int(j)]=val
        if val>1e-6:state["second_ruled"][j]=True
    possible=np.flatnonzero((lower<0)&(upper>0))
    order=possible[np.argsort(abs(upper[possible]+lower[possible])/(upper[possible]-lower[possible]))]
    candidates=([forced_facet] if forced_facet is not None else list(order))
    facet=None
    for j in candidates:
        up=uppers.get(j)
        if up is None:up=extremum(reg,j,True)
        if up<=1e-6:continue
        low=extremum(reg,j,False)
        if low < -1e-6 and unique_facet(reg,j):
            facet=(int(j),low,up);break
    if facet:
        allowed,ruled,extra=facet_deletion_filter(reg,facet[0])
        state["pairs"] &= allowed
        state["mixed_ruled"] |= ruled
    else:extra=-1
    state["first_covered"]|=reg["mask"]
    np.savez("/work/proof_status.npz",**state)
    reg["facet"]=np.array(facet if facet else [-1,0,0])
    np.savez(f"/work/region_{number}.npz",**reg)
    print("region",number,"margin",reg["margin"],"facet",facet,"cross hash matches",extra,
          "remaining first pairs",np.count_nonzero(np.triu(state["pairs"],1)),
          "mixed/single first unruled",sum(~state["mixed_ruled"]),
          "second unruled",sum(~state["second_ruled"]),"seconds",time.time()-start,flush=True)
    return state
