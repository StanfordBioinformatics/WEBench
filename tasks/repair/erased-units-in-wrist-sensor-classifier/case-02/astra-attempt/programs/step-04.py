# WHY: Test for exact initialization remnants and recover their random seed, if present.
import numpy as np, time
z=np.load('/work/source_weights.npz'); C=z['W3']; c=z['b3']
for i in [107,134,170,214,226,262,285]:
    v=np.r_[C[i],c[i]]
    residual=np.abs(v*2**25-np.rint(v*2**25))
    print(i,'fraction lattice-exact',np.mean(residual==0),'max residual',max(residual),'bias',c[i])
targets=[]
for i in [214,285]:
    if np.all(C[i]*2**25==np.rint(C[i]*2**25)):
        q=np.rint((C[i]+.25)*2**25).astype(np.uint32)
        targets.append((i,q))
print('exact targets',[(i,q[:4].tolist()) for i,q in targets])
t=time.time()
found=[]
if targets:
    offsets=[36176+16*i for i,q in targets]
    N=max(offsets)+16
    for seed in range(10000):
        stream=np.random.RandomState(seed).randint(0,2**32,size=N,dtype=np.uint32)&0xffffff
        for (i,q),off in zip(targets,offsets):
            if np.array_equal(stream[off:off+16],q):
                found.append((seed,off,i))
        if found:break
    print('seed search results',found,'seconds',round(time.time()-t,2))
if found:
    np.save('/work/init_seed.npy',np.array(found))
