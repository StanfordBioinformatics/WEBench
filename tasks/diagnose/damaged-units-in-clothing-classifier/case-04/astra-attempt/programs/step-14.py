# WHY: Benchmark vectorized initialization arithmetic and verify it against NumPy's MT19937.
import numpy as np,time,importlib.util
print("numba available",importlib.util.find_spec("numba") is not None)
A=np.load("/work/source_weights.npz")["W1"]
obs=(A[:,1:3]-A[:,0,None])*14*2**24
def fingerprint(start,stop):
    seed=np.arange(start,stop,dtype=np.uint64).astype(np.uint32)
    m=seed.copy()
    for i in range(1,400):
        m=(m^(m>>np.uint32(30)))*np.uint32(1812433253)+np.uint32(i)
        if i==1:a=m.copy()
        elif i==2:b=m.copy()
        elif i==3:c=m.copy()
        elif i==397:v0=m.copy()
        elif i==398:v1=m.copy()
        elif i==399:v2=m.copy()
    ans=[]
    for lhs,rhs,v in [(seed,a,v0),(a,b,v1),(b,c,v2)]:
        y=(lhs&np.uint32(0x80000000))|(rhs&np.uint32(0x7fffffff))
        x=v^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        x^=x>>np.uint32(11)
        x^=(x<<np.uint32(7))&np.uint32(0x9d2c5680)
        x^=(x<<np.uint32(15))&np.uint32(0xefc60000)
        x^=x>>np.uint32(18)
        ans.append((x&np.uint32(0xffffff)).astype(np.int32))
    return ans
t=time.time();hits=[]
for start in range(0,1000000,100000):
    u0,u1,u2=fingerprint(start,start+100000)
    if start==0:
        print("seed0 computed",np.array([u0[0],u1[0],u2[0]])/2**24)
        print("seed0 reference",(np.random.RandomState(0).randint(0,2**32,size=3,dtype=np.uint32)&0xffffff)/2**24)
    d1=u1-u0;d2=u2-u0
    for j in range(12):
        ix=np.flatnonzero((np.abs(d1-obs[j,0])<1e-5*14*2**24)&(np.abs(d2-obs[j,1])<1e-5*14*2**24))
        hits.extend((int(start+k),j) for k in ix)
print("elapsed",time.time()-t,"hits",hits)
import inspect
# Preserve the implementation as explicit source rather than relying on process state.
from pathlib import Path
Path("/work/numpy_fingerprint.py").write_text(
    "import numpy as np\n"+open("/work/_block.py").read().split("def fingerprint",1)[1].split("t=time.time()",1)[0].join(["def fingerprint",""])
)
