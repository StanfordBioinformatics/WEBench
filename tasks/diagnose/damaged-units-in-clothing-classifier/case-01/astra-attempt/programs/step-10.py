# WHY: Search seeds using upper-layer weight fingerprints, independent of whether any particular W1 row is healthy.
import numpy as np,time
D=np.load("/work/source.npz"); B=D["W2"]
rows=np.array([0,4,11,18,30,58])
idx=(9420+rows[:,None]*12+np.arange(12)[None,:]).ravel()
target=B[rows]; target=target-target.mean(axis=1,keepdims=True)
def temper(z):
    z=z.copy()
    z^=z>>np.uint32(11); z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
    z^=(z<<np.uint32(15))&np.uint32(0xefc60000); z^=z>>np.uint32(18)
    return z
def twist(s):
    for lo,hi,off in [(0,227,397),(227,454,-227),(454,623,-227)]:
        y=(s[lo:hi]&np.uint32(0x80000000))|(s[lo+1:hi+1]&np.uint32(0x7fffffff))
        s[lo:hi]=s[lo+off:hi+off]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    y=(s[623]&np.uint32(0x80000000))|(s[0]&np.uint32(0x7fffffff))
    s[623]=s[396]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
def get_init(seeds,idx):
    s=np.empty((624,len(seeds)),dtype=np.uint32); s[0]=seeds
    for i in range(1,624):
        p=s[i-1]; s[i]=np.uint32(1812433253)*(p^(p>>np.uint32(30)))+np.uint32(i)
    out=np.empty((len(idx),len(seeds)),dtype=np.uint32)
    for block in range(int(idx.max())//624+1):
        twist(s); sel=(idx//624==block)
        if sel.any(): out[sel]=temper(s[idx[sel]%624])
    return (out&np.uint32(0xffffff)).astype(np.float64)/(2**24)*2/np.sqrt(12)-1/np.sqrt(12)
raw=np.random.RandomState(123).randint(0,2**32,size=int(idx.max()+1),dtype=np.uint32)
ref=(raw[idx]&np.uint32(0xffffff)).astype(np.float64)/(2**24)*2/np.sqrt(12)-1/np.sqrt(12)
print("generator reference error",np.max(abs(get_init(np.array([123],dtype=np.uint32),idx)[:,0]-ref)))
t=time.time(); best=[]
for start in range(0,100000,2000):
    seeds=np.arange(start,start+2000,dtype=np.uint32)
    ini=get_init(seeds,idx).T.reshape(-1,len(rows),12)
    ini=ini-ini.mean(axis=2,keepdims=True)
    err=np.mean((ini-target[None])**2,axis=(1,2))
    for q in np.argsort(err)[:2]:
        best.append((float(err[q]),int(seeds[q])))
    best=sorted(best)[:15]
print("elapsed",time.time()-t,"best",best)
np.savez("/work/fixed_seed_scan.npz",results=np.array(best))
# Save this weight-only initializer helper for possible follow-up.
from pathlib import Path
Path("/work/init_search.py").write_text(
    "import numpy as np\n"+
    __import__("inspect").getsource(temper)+
    __import__("inspect").getsource(twist)+
    __import__("inspect").getsource(get_init))
