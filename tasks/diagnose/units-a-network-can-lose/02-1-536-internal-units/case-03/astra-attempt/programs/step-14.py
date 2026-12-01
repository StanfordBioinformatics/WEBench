# WHY: Finish exhaustive first-layer and cross-layer removal-set exclusions.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,numpy as np
sys.path.insert(0,"/work")
from region_screen import make_cell,screen
d=np.load("/work/source_arrays.npz")
state={k:v for k,v in np.load("/work/screen_state.npz").items()}
cell=make_cell(1713,state,492)
np.savez("/work/cell13.npz",**cell)
state=screen(cell,state,cell["kinks"][:3],d)
np.savez("/work/screen_state.npz",**state)
print("Unresolved first singles",np.flatnonzero(state["singles"]).tolist())
print("Unresolved first pairs",np.argwhere(state["pairs"]).tolist())
print("Unresolved cross pairs",np.argwhere(state["cross"]).tolist())
print("Unresolved seconds",np.flatnonzero(~state["second_excluded"]).tolist())
