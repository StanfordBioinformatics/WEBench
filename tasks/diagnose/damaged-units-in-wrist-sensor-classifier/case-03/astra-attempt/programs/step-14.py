# WHY: Optimize the weight-fingerprint computation; all scores are exact comparisons to untouched weights.
import numpy as np,time,sys
sys.path.insert(0,"/work")
import seed_vector as sv
def draw_fast(seeds):
    saved={}; s=seeds.copy(); tmp=np.empty_like(s)
    bs=set(sv.base)
    if 0 in bs:saved[0]=s.copy()
    mult=np.uint32(1812433253)
    for k in range(1,max(sv.base)+1):
        np.right_shift(s,30,out=tmp)
        np.bitwise_xor(s,tmp,out=s)
        np.multiply(s,mult,out=s)
        np.add(s,np.uint32(k),out=s)
        if k in bs:saved[k]=s.copy()
    for k in sv.ops:
        y=(saved[k-624]&np.uint32(0x80000000))|(saved[k-623]&np.uint32(0x7fffffff))
        saved[k]=saved[k-227]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    y=saved[sv.n]
    y=y^(y>>np.uint32(11))
    y=y^((y<<np.uint32(7))&np.uint32(0x9d2c5680))
    y=y^((y<<np.uint32(15))&np.uint32(0xefc60000))
    return y^(y>>np.uint32(18))
print("fast match",np.array_equal(draw_fast(np.arange(100,dtype=np.uint32)),sv.vector_draw(np.arange(100,dtype=np.uint32))))
for size in [4096,8192,16384,32768,65536,131072]:
    t=time.time()
    for lo in range(0,2097152,size):
        draw_fast(np.arange(lo,lo+size,dtype=np.uint32))
    print("batch",size,"seconds per million",(time.time()-t)/2)
import inspect
with open("/work/seed_fast.py","w") as f:
    f.write("import numpy as np\nimport seed_vector as sv\n")
    f.write(inspect.getsource(draw_fast))
