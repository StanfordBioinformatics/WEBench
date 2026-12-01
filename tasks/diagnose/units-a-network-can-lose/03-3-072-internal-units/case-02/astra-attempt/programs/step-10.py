# WHY: Improve activation-region coverage by prioritizing unresolved first-layer branches, while retaining exact kink-based exclusion.
from pathlib import Path
p=Path("/work/region_tools.py")
s=p.read_text().replace("def make_region(seed, force=None):","def make_region(seed, force=None, targets=None):")
s=s.replace('    width=Z["hi"]-Z["lo"]', '''    if targets is not None:
        tg={}
        for i in targets:
            tg[int(R["gid"][i])]=int(np.sign(R["factors"][i]))
        first=list(rng.permutation(list(tg)))
        order=first+[g for g in order if g not in tg]
        for g in first: pref[g]=tg[g]
    width=Z["hi"]-Z["lo"]''')
p.write_text(s)
import numpy as np,sys,time
sys.path.insert(0,"/work")
from region_tools import *
state=np.load("/work/candidates.npz")
single=state["single"].copy(); pairs=state["pairs"].copy()
live2=state["live2"].copy(); covered1=state["covered1"].copy(); regions=list(state["regions"])
start=time.time()
for rid in range(9,24):
    targets=np.flatnonzero(single)
    signs,active,H,Q,margin=make_region(1301+53*rid,targets=targets)
    lower,upper,kink,cl,ch=affine_bounds(Q,signs,True)
    assert len(set(canonical(row) for row in Q))==n
    if kink>=0:
        ss,pp,matches=kink_candidates(H,Q,kink)
        single &= ss; pairs &= pp
    live2 |= lower>1e-7
    covered1 |= active; regions.append(rid)
    np.savez(f"/work/region_{rid}.npz",signs=signs,active=active,H=H,Q=Q,margin=margin,
             lower=lower,upper=upper,kink=kink,coordlo=cl,coordhi=ch)
    np.savez("/work/candidates.npz",single=single,pairs=pairs,live2=live2,covered1=covered1,regions=regions)
    print("region",rid,"kink",kink,"single",single.sum(),"pairs",pairs.sum()//2,
          "live2",live2.sum(),"coverage",covered1.sum(),flush=True)
    if not single.any() and pairs.sum()==2: break
print("elapsed",time.time()-start)
print("remaining singles",np.flatnonzero(single).tolist())
print("remaining first pairs",np.transpose(np.nonzero(np.triu(pairs,1))).tolist())
print("unproven second live",np.flatnonzero(~live2).tolist())
