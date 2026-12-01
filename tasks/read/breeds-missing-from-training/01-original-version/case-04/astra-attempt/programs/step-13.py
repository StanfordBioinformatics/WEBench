# WHY: Check two remaining common parent-RNG families for the initialization seed, using only deterministic RNG comparisons.
import numpy as np, random, time, datetime
target=717662640
matches_mt=[]
def scan_mt(seeds):
    first=np.empty((65,len(seeds)),dtype=np.uint32)
    x=np.asarray(seeds,dtype=np.uint32).copy()
    first[0]=x
    for i in range(1,461):
        x=np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(i)
        if i<=64: first[i]=x
        if i>=397:
            k=i-397
            y=(first[k]&np.uint32(0x80000000))|(first[k+1]&np.uint32(0x7fffffff))
            z=x^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
            z^=z>>np.uint32(11)
            z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
            z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
            z^=z>>np.uint32(18)
            masked=z&np.uint32(2**30-1)
            for j in np.flatnonzero((masked==target)|(masked==target-1)):
                matches_mt.append((int(seeds[j]),k,int(z[j])))
t=time.time()
for lo in range(0,1000000,65536):
    scan_mt(np.arange(lo,min(lo+65536,1000000),dtype=np.uint32))
dates=[]
d=datetime.date(2019,1,1)
while d<datetime.date(2031,1,1):
    dates.append(int(d.strftime("%Y%m%d")))
    d+=datetime.timedelta(days=1)
scan_mt(np.asarray(dates,dtype=np.uint32))
print("NumPy RandomState candidates:",matches_mt,"seconds",time.time()-t)

wanted=set()
for y in [target,target-1]:
    wanted.add(y)
    wanted.update(range(2*y,2*y+2))
    wanted.update(range(4*y,4*y+4))
wanted=np.array(sorted(wanted),dtype=np.uint32)
matches_py=[]
t=time.time()
for lo in range(0,1000000,4096):
    hi=min(lo+4096,1000000)
    rows=[]
    for s in range(lo,hi):
        r=random.Random(s)
        rows.append([r.getrandbits(32) for _ in range(32)])
    words=np.asarray(rows,dtype=np.uint32)
    for i,j in np.argwhere(np.isin(words,wanted)):
        matches_py.append((lo+int(i),int(j),int(words[i,j])))
print("Python Random candidates:",matches_py,"seconds",time.time()-t)
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
for family,found in [("RandomState",matches_mt),("python",matches_py)]:
    for parent,j,word in found:
        if family=="RandomState":
            for high in [10**9,2**30,2**31-1,2**31,2**32-1]:
                r=np.random.RandomState(parent)
                pp=r.choice(7,4,replace=False); side=r.randint(0,2,4)
                model_seed=int(r.randint(0,high))
                if model_seed==target:
                    print("Exact after-selection match",family,parent,high,
                          [pairs[int(p)][int(b)] for p,b in zip(pp,side)])
        else:
            for high in [10**9,2**30,2**31-1,2**31,2**32-1]:
                r=random.Random(parent)
                pp=r.sample(range(7),4); side=[r.randrange(2) for _ in range(4)]
                model_seed=r.randrange(high)
                if model_seed==target:
                    print("Exact after-selection match",family,parent,high,
                          [pairs[p][b] for p,b in zip(pp,side)])
open("/work/other_parent_results.txt","w").write(repr({"mt":matches_mt,"python":matches_py}))
