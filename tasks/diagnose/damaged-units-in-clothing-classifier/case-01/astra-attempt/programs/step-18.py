# WHY: Benchmark a complete initialization-fingerprint search using weight differences, not network behavior.
import numpy as np,time,shutil
from pathlib import Path
print("available compilers", {x:shutil.which(x) for x in ["gcc","g++","clang"]})
A=np.load("/work/source.npz")["W1"]
target=(A[0,[1,26,27]]-A[0,0])*(2**24*14)
print("corner mantissa-difference targets",target)
def stream(seeds):
    p=seeds.copy(); saved={0:seeds}
    for i in range(1,425):
        p=np.uint32(1812433253)*(p^(p>>np.uint32(30)))+np.uint32(i)
        if i in [1,2,26,27,28,397,398,423,424]: saved[i]=p.copy()
    vals=[]
    for i in [0,1,26,27]:
        y=(saved[i]&np.uint32(0x80000000))|(saved[i+1]&np.uint32(0x7fffffff))
        z=saved[i+397]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11); z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000); z^=z>>np.uint32(18)
        vals.append((z&np.uint32(0xffffff)).astype(np.int32))
    return np.stack(vals,axis=1)
t=time.time()
for start in range(0,1000000,20000):
    q=stream(np.arange(start,start+20000,dtype=np.uint32))
print("numpy seconds per million seeds",time.time()-t)
print("estimated full scan seconds",(time.time()-t)*4295)
