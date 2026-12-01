# WHY: Intersect necessary silence conditions from additional full activation regions, targeting first-layer units not yet ruled out singly.
import numpy as np, sys,time
sys.path.insert(0,"/work")
from region_tools import *
state=np.load("/work/candidates.npz")
single=state["single"].copy(); pairs=state["pairs"].copy()
live2=state["live2"].copy(); covered1=state["covered1"].copy(); regions=list(state["regions"])
start=time.time()
for rid in range(1,9):
    remaining=np.flatnonzero(single)
    force=None
    if len(remaining):
        i=int(remaining[0])
        force=(int(R["gid"][i]),int(np.sign(R["factors"][i])))
    signs,active,H,Q,margin=make_region(1301+53*rid,force)
    lower,upper,kink,cl,ch=affine_bounds(Q,signs,True)
    assert len(set(canonical(row) for row in Q))==n
    if kink>=0:
        ss,pp,matches=kink_candidates(H,Q,kink)
        single &= ss; pairs &= pp
    live2 |= lower>1e-7
    covered1 |= active
    regions.append(rid)
    np.savez(f"/work/region_{rid}.npz",signs=signs,active=active,H=H,Q=Q,margin=margin,
             lower=lower,upper=upper,kink=kink,coordlo=cl,coordhi=ch)
    np.savez("/work/candidates.npz",single=single,pairs=pairs,live2=live2,covered1=covered1,regions=regions)
    print("region",rid,"margin",margin,"kink",kink,"single",single.sum(),
          "pairs",pairs.sum()//2,"live2",live2.sum(),"first coverage",covered1.sum(),flush=True)
print("elapsed",time.time()-start)
print("remaining singles",np.flatnonzero(single).tolist())
print("unproven second live",np.flatnonzero(~live2).tolist())
