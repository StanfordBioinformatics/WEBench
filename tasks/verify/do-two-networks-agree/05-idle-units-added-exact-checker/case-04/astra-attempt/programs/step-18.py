# WHY: Correct the preactivation-difference bound used in the strengthened MILP, then verify four independently defined activation cells.
from pathlib import Path
p=Path("/work/cell_solver.py")
s=p.read_text().replace('ud=min(pair[3],pre[0]-high.fun+1e-9)','ud=max(0,pre[0]-high.fun+1e-9)')
p.write_text(s)
import sys,time,warnings
warnings.filterwarnings("ignore",message="Unrecognized options detected")
sys.path.insert(0,"/work")
from cell_solver import verify_cell
results=[]
t=time.time()
for seed,mask in [(0,0),(0,1),(1,0),(1,1)]:
    r=verify_cell(seed,mask,45,1.02)
    results.append((seed,mask,r))
    if r and r.get("witness") is not None:break
print("seconds",time.time()-t)
print(results)
