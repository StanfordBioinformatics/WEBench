# WHY: Continue exact symbolic removal-set exclusion on additional activation regions.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,numpy as np
sys.path.insert(0,"/work")
from region_screen import make_cell,screen
d=np.load("/work/source_arrays.npz")
state={k:v for k,v in np.load("/work/screen_state.npz").items()}
for n in range(7,13):
    unresolved=np.flatnonzero(state["singles"])
    if not len(unresolved):break
    cell=make_cell(1700+n,state,int(unresolved[0]))
    np.savez(f"/work/cell{n}.npz",**cell)
    state=screen(cell,state,cell["kinks"][:3],d)
    np.savez("/work/screen_state.npz",**state)
    print("After region",n,"second-only unresolved",int((~state["second_excluded"]).sum()),flush=True)
print("Unresolved first singles",np.flatnonzero(state["singles"]).tolist())
print("Unresolved first pairs",np.argwhere(state["pairs"]).tolist())
print("Unresolved cross count",int(state["cross"].sum()))
print("Unresolved seconds",np.flatnonzero(~state["second_excluded"]).tolist())
