# WHY: Test whether corner-weight differences identify an initialization seed; this compares weights only.
import numpy as np, importlib.util, time
D=np.load("/work/source.npz"); A=D["W1"]
print("torch available:", importlib.util.find_spec("torch") is not None)
# Reproduce MT19937's first outputs for batches of integer seeds, then
# convert their low 24 bits to PyTorch-style uniform initialization weights.
def initial_first(seeds, n=4):
    s=np.empty((624,len(seeds)),dtype=np.uint32)
    s[0]=seeds
    for i in range(1,624):
        p=s[i-1]
        s[i]=np.uint32(1812433253)*(p^(p>>np.uint32(30)))+np.uint32(i)
    out=[]
    for i in range(n):
        y=(s[i]&np.uint32(0x80000000))|(s[i+1]&np.uint32(0x7fffffff))
        z=s[i+397]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11); z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000); z^=z>>np.uint32(18)
        u=(z&np.uint32(0xffffff)).astype(np.float32)/np.float32(2**24)
        out.append((u*np.float32(2/28)-np.float32(1/28)).astype(np.float64))
    return np.stack(out,axis=1)
if importlib.util.find_spec("torch") is not None:
    import torch
    torch.manual_seed(123)
    z=torch.empty(4).uniform_(-1/28,1/28).numpy()
    print("generator verification",z,initial_first(np.array([123],dtype=np.uint32))[0])
target=A[0,:4]-A[0,0]
best=[]
t=time.time()
for start in range(0,200000,5000):
    seeds=np.arange(start,start+5000,dtype=np.uint32)
    init=initial_first(seeds)
    err=np.max(np.abs(init[:,1:3]-init[:,:1]-target[None,1:3]),axis=1)
    for q in np.argsort(err)[:2]:
        best.append((err[q],int(seeds[q]),init[q],init[q]-init[q,0]-target))
best.sort(key=lambda x:x[0])
print("elapsed",time.time()-t,"target differences",target)
for r in best[:10]: print(r)
np.savez("/work/seed_scan.npz",seeds=np.array([r[1] for r in best[:20]]),errors=np.array([r[0] for r in best[:20]]))
