# WHY: Complete the exact fixed-offset 32-bit seed search, stopping immediately if a full signature matches.
from pathlib import Path
import numpy as np,sys,time,multiprocessing as mp,importlib
p=Path("/work/seed_worker.py")
code=p.read_text()
code=code.replace("import numpy as np\n","import numpy as np\nfrom pathlib import Path\n",1)
code=code.replace("    for begin in range(lo,hi,batch):\n",
"""    for begin in range(lo,hi,batch):
        if (begin-lo) % (batch*64) == 0 and Path("/work/exact_seed_found.npz").exists():
            return lo,begin,short,matches
""")
p.write_text(code)
sys.path.insert(0,"/work")
import seed_worker
importlib.reload(seed_worker)
start=time.time()
mid=(202_200_000+2**32)//2
ranges=[(202_200_000,mid),(mid,2**32)]
with mp.get_context("fork").Pool(2) as pool:
    result=pool.map(seed_worker.search_range,ranges)
print("seconds",time.time()-start,"results",result)
if Path("/work/exact_seed_found.npz").exists():
    print("EXACT SEED",int(np.load("/work/exact_seed_found.npz")["seed"]))
else:
    print("No fixed-offset seed match in the 32-bit seed space.")
np.savez("/work/seed_full_result.npz",results=np.array([str(r) for r in result]))
