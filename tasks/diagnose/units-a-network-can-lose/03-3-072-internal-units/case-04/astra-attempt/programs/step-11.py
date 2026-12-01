# WHY: Use symbolic kink-preservation tests to exclude silent sets; use LP optima, not point evaluations, for liveness.
from pathlib import Path
p=Path("/work/region_analysis.py")
p.write_text(p.read_text()+r'''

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
''')
import sys, importlib
sys.path.insert(0,"/work")
import region_analysis as ra
reg={k:v for k,v in __import__("numpy").load("/work/region_0.npz").items()}
state=ra.analyze_region(reg,0,48)
