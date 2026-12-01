# WHY: Verify additional whole activation cells selected from weight-derived global LPs, using MILP rather than behavioral search.
import sys,time,warnings
warnings.filterwarnings("ignore",message="Unrecognized options detected")
sys.path.insert(0,"/work")
from cell_solver import verify_cell
results=[];t=time.time()
for seed in range(2,9):
    r=verify_cell(seed,0,30,1.02)
    results.append((seed,0,r))
    if r and r.get("witness") is not None:break
print("seconds",time.time()-t)
print(results)
