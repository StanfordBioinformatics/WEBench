# WHY: Check local arithmetic tooling and time a parallel weight-initialization search.
import shutil, time, multiprocessing as mp, runpy, numpy as np
for name in ("cc","clang","clang++","g++","tcc","as","ld","rustc"):
    print(name,shutil.which(name))
scan=runpy.run_path("/work/seed_scan_numpy.py")["scan"]
target=np.asarray(W["conv1_w"])[0].copy()
def worker(bounds):
    return scan(*bounds,target)
start=time.time()
with mp.get_context("fork").Pool(2) as pool:
    results=pool.map(worker,[(10_000_000,20_000_000),(20_000_000,30_000_000)])
print("Parallel elapsed:",round(time.time()-start,2))
print("Matches:",results)
np.save("/work/seed_hits_10_30m.npy",np.asarray(sum(results,[])).reshape(-1,3))
