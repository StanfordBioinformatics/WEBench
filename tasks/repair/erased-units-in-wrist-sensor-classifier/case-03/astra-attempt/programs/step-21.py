# WHY: Benchmark a NumPy-only exact initialization filter and check available numerical acceleration.
import numpy as np,time,importlib.util
for name in ["numba","numexpr","Cython"]:
    try:
        print(name,"available",importlib.util.find_spec(name) is not None)
    except ImportError:
        print(name,"unavailable")
m=np.load("/work/mt_jump_masks.npz")["masks"]
print("nonzero state words per output bit",np.count_nonzero(m,axis=1))
print("last nonzero state index",np.max(np.flatnonzero(m[0])))
for n in [4096,16384,65536]:
    start=time.time()
    x=np.arange(n,dtype=np.uint32)
    acc=np.zeros(n,dtype=np.uint32)
    for i in range(624):
        if i:
            x=(x^(x>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(i)
        if m[0,i]:acc^=x&m[0,i]
    dt=time.time()-start
    # Parity reduction is still linear integer algebra.
    acc^=acc>>np.uint32(16);acc^=acc>>np.uint32(8);acc^=acc>>np.uint32(4)
    parity=(np.uint32(0x6996)>>(acc&np.uint32(15)))&np.uint32(1)
    print("batch",n,"seconds",round(dt,4),"first-bit seeds/sec",round(n/dt),
          "filter ones",int(parity.sum()))
