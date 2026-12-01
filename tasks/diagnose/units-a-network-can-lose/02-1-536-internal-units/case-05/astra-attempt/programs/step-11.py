# WHY: Cover additional first-layer phases with LP-defined regions and eliminate impossible deletion sets using exact affine/kink certificates.
import sys,numpy as np,time
sys.path.insert(0,"/work")
from region_helpers import *
P=dict(np.load("/work/progress.npz"))
first,mixed,second,positive=[P[k] for k in ["first","mixed","second","positive"]]
n=int(P["ncells"]); bounds=np.load("/work/bounds.npz")
difficulty=bounds["U"]/(bounds["U"]-bounds["L"])
rng=np.random.default_rng(41073)
for count in range(5):
    missing=np.flatnonzero(np.diag(first)|mixed)
    if len(missing):
        target=int(missing[np.argmin(difficulty[missing])])
        g=int(Q["gid"][target]); s=int(Q["sgn"][target])
        order=np.r_[g,rng.permutation(np.delete(np.arange(len(T)),g))]
        cell=make_cell(order,(g,s))
    else:
        target=-1; cell=make_cell(rng.permutation(len(T)))
    needed=np.flatnonzero(~positive)
    _,maxs=affine_bounds(cell,needed)
    update_second(second,positive,cell,maxs)
    amin,amax=affine_bounds(cell,np.arange(20),both=True)
    anchors=np.flatnonzero((amin<-1e-5)&(amax>1e-5))
    certified=[]
    for j in anchors:
        shifts,info=kink_certificate(cell,int(j))
        if shifts is not None:
            update_first(first,mixed,shifts); certified.append(int(j))
            if len(certified)==2: break
    if len(certified)<2: print("WARNING limited anchors",anchors.tolist())
    cell.update(maxs=maxs,anchor_mins=amin,anchor_maxs=amax,anchors=np.array(certified))
    np.savez("/work/cell%d.npz"%n,**cell)
    n+=1
    print("cell",n-1,"target",target,"margin",cell["margin"],"anchors",certified,
          "first singles",sum(np.diag(first)),"first pairs",np.count_nonzero(np.triu(first,1)),
          "mixed locations",sum(mixed),"second positive",sum(positive),
          "second pairs",np.count_nonzero(np.triu(second,1)),flush=True)
    np.savez("/work/progress.npz",first=first,mixed=mixed,second=second,positive=positive,ncells=n)
print("unresolved second units",np.flatnonzero(~positive).tolist())
