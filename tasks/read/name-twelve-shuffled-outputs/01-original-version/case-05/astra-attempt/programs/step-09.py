# WHY: Verify weak seed candidates against independent weights and benchmark an exact MT19937 implementation.
import numpy as np,time
from scipy.signal import correlate
cands=set()
for path in ["/work/seed_conv_20k.npy","/work/seed_conv_1m.npy","/work/seed_scan_20k.npy","/work/seed_scan_initial.npy"]:
    for row in np.load(path): cands.add(int(row[1]))
bt=np.asarray(W["fc1_b"]);bt=bt-bt.mean();bt/=np.linalg.norm(bt)
results=[]
for seed in cands:
    r=np.random.RandomState(seed).randint(0,2**32,size=400000,dtype=np.uint32)
    f=(r&0xffffff).astype(float)/2**24-.5
    cc=correlate(f,bt,mode="valid",method="fft")
    p=int(np.argmax(cc))
    z=f[p:p+128];v=float(cc[p]/np.linalg.norm(z-z.mean()))
    results.append((v,seed,p))
print("bias fingerprint, allowing any offset <400000:",sorted(results,reverse=True)[:10])

code=r'''
import numpy as np
def first_draws(seeds,n):
    seeds=np.asarray(seeds,dtype=np.uint32)
    state=np.empty((624,len(seeds)),np.uint32)
    state[0]=seeds
    for i in range(1,624):
        x=state[i-1]
        state[i]=np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(i)
    out=np.empty((n,len(seeds)),np.uint32)
    for i in range(n):
        j=i%624
        y=(state[j]&np.uint32(0x80000000)) | (state[(j+1)%624]&np.uint32(0x7fffffff))
        state[j]=state[(j+397)%624]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z=state[j].copy()
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        out[i]=z
    return out
'''
open("/work/mt_batch.py","w").write(code)
exec(code)
r=first_draws([0,1234,9999],1696)
print("MT checks",[np.array_equal(r[:,j],np.random.RandomState(s).randint(0,2**32,1696,dtype=np.uint32)) for j,s in enumerate([0,1234,9999])])
t=time.time()
for start in range(0,100000,8192):
    r=first_draws(np.arange(start,min(start+8192,100000),dtype=np.uint32),436)
print("100k batch seconds",time.time()-t)
