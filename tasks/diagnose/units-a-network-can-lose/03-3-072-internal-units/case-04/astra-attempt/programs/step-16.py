# WHY: Tighten whole-region bounds to accelerate LP facet discovery without evaluating any input.
from pathlib import Path
p=Path("/work/region_analysis.py")
p.write_text(p.read_text()+r'''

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
''')
import sys,importlib,time,numpy as np
sys.path.insert(0,"/work")
import region_analysis as ra
importlib.reload(ra)
bounds=np.load("/work/l1structure.npz");ratio=bounds["U"]/(bounds["U"]-bounds["L"])
for n in range(11,17):
    state=ra.load_status();todo=np.flatnonzero(~state["mixed_ruled"])
    if len(todo):
        i=int(todo[np.argmin(ratio[todo])]);forced=(int(ra.Q["grp"][i]),int(ra.Q["sgn"][i]))
    else:i=None;forced=None
    print("target",i,flush=True)
    reg=ra.make_region(202600+n,forced=forced)
    state=ra.analyze_region(reg,n)
print("remaining first",np.flatnonzero(~state["mixed_ruled"]).tolist())
print("remaining second",np.flatnonzero(~state["second_ruled"]).tolist())
