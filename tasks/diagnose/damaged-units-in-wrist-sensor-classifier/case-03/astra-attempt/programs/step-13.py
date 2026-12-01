# WHY: Benchmark a vectorized exact seed-fingerprint search derived from the MT19937 recurrence.
import numpy as np,time
D=np.load("/work/source.npz")
offset=12*96+12+61*12
goal=int(round((D["W2"][61,0]+1/np.sqrt(12))/(2/np.sqrt(12))*2**24))
n=offset+624
needed=set()
def visit(t):
    if t in needed:return
    needed.add(t)
    if t>=624:
        for j in [t-624,t-623,t-227]: visit(j)
visit(n)
base=sorted(t for t in needed if t<624)
ops=sorted(t for t in needed if t>=624)
print("target index",offset,"low24",goal,"base words",len(base),"max",max(base),"twist ops",len(ops))
def vector_draw(seeds):
    saved={}; s=seeds
    bs=set(base)
    if 0 in bs:saved[0]=s
    for k in range(1,max(base)+1):
        s=np.uint32(1812433253)*(s^(s>>np.uint32(30)))+np.uint32(k)
        if k in bs:saved[k]=s
    for k in ops:
        y=(saved[k-624]&np.uint32(0x80000000))|(saved[k-623]&np.uint32(0x7fffffff))
        saved[k]=saved[k-227]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    y=saved[n]
    y=y^(y>>np.uint32(11))
    y=y^((y<<np.uint32(7))&np.uint32(0x9d2c5680))
    y=y^((y<<np.uint32(15))&np.uint32(0xefc60000))
    y=y^(y>>np.uint32(18))
    return y
test=np.array([0,1,42,2025,10000,123456789],dtype=np.uint32)
got=vector_draw(test)
ref=np.array([np.random.RandomState(int(s)).randint(0,2**32,size=offset+1,dtype=np.uint32)[-1] for s in test])
print("recurrence matches numpy",np.array_equal(got,ref))
t=time.time(); hits=[]
for lo in range(0,1048576,8192):
    seeds=np.arange(lo,lo+8192,dtype=np.uint32)
    y=vector_draw(seeds)&np.uint32(0xffffff)
    hits.extend(seeds[y==goal].tolist())
print("seconds per million",time.time()-t,"hits",hits)
# Save the standalone search routine, comprised solely of RNG arithmetic.
import inspect
src=inspect.getsource(vector_draw)
with open("/work/seed_vector.py","w") as f:
    f.write("import numpy as np\n")
    f.write("base="+repr(base)+"\nops="+repr(ops)+"\nn="+repr(n)+"\n")
    f.write(src)
