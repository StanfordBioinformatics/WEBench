# WHY: Cover unresolved removals with additional full-box activation-region and kink certificates.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,numpy as np
sys.path.insert(0,"/work")
from region_screen import make_cell,screen
d=np.load("/work/source_arrays.npz")
state={k:v for k,v in np.load("/work/screen_state.npz").items()}
for n in range(2,7):
    unresolved=np.flatnonzero(state["singles"])
    forced=int(unresolved[0]) if len(unresolved) else None
    cell=make_cell(1700+n,state,forced)
    np.savez(f"/work/cell{n}.npz",**cell)
    state=screen(cell,state,cell["kinks"][:3],d)
    np.savez("/work/screen_state.npz",**state)
    print("After region",n,"second-only unresolved",int((~state["second_excluded"]).sum()),flush=True)
print("Unresolved first singles",np.flatnonzero(state["singles"]).tolist())
print("Unresolved first pairs count",int(state["pairs"].sum()))
print("Unresolved cross count",int(state["cross"].sum()))
print("Unresolved seconds",np.flatnonzero(~state["second_excluded"]).tolist())
