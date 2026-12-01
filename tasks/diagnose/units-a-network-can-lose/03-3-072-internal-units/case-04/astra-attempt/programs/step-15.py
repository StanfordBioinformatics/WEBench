# WHY: Cover remaining first-layer units using LP-built activation regions forced onto their active side.
import sys,time,numpy as np
sys.path.insert(0,"/work")
import region_analysis as ra
b=np.load("/work/l1structure.npz"); ratio=b["U"]/(b["U"]-b["L"])
t=time.time()
for n in range(5,11):
    state=ra.load_status()
    todo=np.flatnonzero(~state["mixed_ruled"])
    if len(todo):
        i=int(todo[np.argmin(ratio[todo])])
        forced=(int(ra.Q["grp"][i]),int(ra.Q["sgn"][i]))
    else:i=None;forced=None
    print("target",i,flush=True)
    reg=ra.make_region(202600+n,forced=forced)
    state=ra.analyze_region(reg,n)
print("batch seconds",time.time()-t)
print("remaining first units",np.flatnonzero(~state["mixed_ruled"]).tolist())
print("remaining second units",np.flatnonzero(~state["second_ruled"]).tolist())
print("remaining first pairs",np.argwhere(np.triu(state["pairs"],1)).tolist()[:100])
