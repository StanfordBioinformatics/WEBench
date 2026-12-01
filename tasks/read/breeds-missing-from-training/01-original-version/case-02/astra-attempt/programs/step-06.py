# WHY: Check the seed-search arithmetic against known initialization arrays and available local numerical libraries.
import numpy as np, importlib.util, time, runpy
scan=runpy.run_path("/work/seed_scan_numpy.py")["scan"]
for off in (0,128):
    r=np.random.RandomState(12345).randint(0,2**32,off+45,dtype=np.uint32)
    template=(r[off:]&0xffffff).astype(float)/2**24-.5
    print("Sanity check offset",off,scan(12340,12350,template))
for name in ("numba","llvmlite","numexpr","Cython"):
    spec=importlib.util.find_spec(name)
    print(name, "available" if spec else "unavailable")
# Filter-by-filter shape statistics, independent of any input or activation.
w=np.asarray(W["conv1_w"]).reshape(32,45)
z=(w-w.mean(1,keepdims=True))/w.std(1,keepdims=True)
print("Conv1 per-filter excess kurtoses:",np.round(np.mean(z**4,axis=1)-3,3))
