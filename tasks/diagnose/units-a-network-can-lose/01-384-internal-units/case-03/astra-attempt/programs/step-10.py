# WHY: Extend the activation-region certificates to every first-layer unit without evaluating any chosen input.
import sys,numpy as np
sys.path.insert(0,"/work")
from region_tools import *
from pair_cert import *
state={k:v.copy() for k,v in np.load("/work/pair_state.npz").items()}
for idx in range(1,9):
    unseen=np.flatnonzero(~state["active1"])
    prefer=np.where(np.arange(m)%2==idx%2,1,-1)
    order=[]
    for i in unseen:
        k=int(c["gid"][i])
        prefer[k]=1 if c["s"][i]>0 else -1
        if k not in order:order.append(k)
    if idx%2==0:order=order[::-1]
    order+= [k for k in np.roll(np.arange(m),idx*11) if k not in order]
    signs,margin=make_cell(prefer,order)
    act,H,G,P,q=cell_data(signs);L,U=cell_bounds(G,P,q)
    cell=dict(signs=signs,margin=margin,act=act,H=H,G=G,P=P,q=q,L=L,U=U)
    np.savez(f"/work/cell{idx}.npz",**cell)
    used=process_cell(cell,state,idx)
    print("cell",idx,"margin",margin,"first coverage",state["active1"].sum(),
          "second coverage",state["active2"].sum(),"unresolved first pairs",state["fp"].sum(),
          "mixed first units",state["mixed"].sum(),"second pairs",state["sp"].sum(),"hinges",used)
    np.savez("/work/pair_state.npz",**state)
    if np.all(state["active1"]):break
print("unresolved first pairs",FP[state["fp"]].tolist())
print("unresolved mixed first units",np.flatnonzero(state["mixed"]).tolist())
print("second rows not positive in cells",np.flatnonzero(~state["active2"]).tolist())
print("last cell",idx)
