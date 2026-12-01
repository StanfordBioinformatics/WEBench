# WHY: Test weight-initialization fingerprints under common RNG seeding schemes,
# and solve a relation between conv1 weights and biases. No inputs or network outputs are used.
import numpy as np, random, time
outer_seeds = list(range(4096)) + [4321,5678,6789,7890,9876,10000,12345,123456,54321,31415,27182,20240,20250,20260,202400,202500,202600,123456789]
rows=[]
for outer in outer_seeds:
    r=np.random.default_rng(outer).integers(0,2**32,size=24,dtype=np.uint32).astype(np.uint64)
    for code, bound in enumerate([2**31-1,2**31,2**32,10**9]):
        vals=(r*bound)>>np.uint64(32)
        rows.extend((int(v),outer,code,j) for j,v in enumerate(vals))
    r=np.random.RandomState(outer).randint(0,2**32,size=24,dtype=np.uint32).astype(np.uint64)
    for code,mask in enumerate([0xffffffff,0x7fffffff,0x3fffffff],10):
        vals=r & mask
        rows.extend((int(v),outer,code,j) for j,v in enumerate(vals))
    rr=random.Random(outer)
    r=np.array([rr.getrandbits(32) for _ in range(24)],np.uint64)
    for code,shift in enumerate([0,1,2],20):
        rows.extend((int(v),outer,code,j) for j,v in enumerate(r>>shift))
rows=np.asarray(rows,dtype=np.int64)
_,idx=np.unique(rows[:,0],return_index=True)
rows=rows[idx]
np.save("/work/compound_seed_provenance.npy",rows)
print("Distinct model seed candidates:",len(rows))
w=np.asarray(W["conv2_w"]).reshape(64,480)
w=(w-w.mean(axis=1,keepdims=True))/w.std(axis=1,keepdims=True)
n=3072
t=w.ravel()[:n].copy()
t/=np.linalg.norm(t)
offsets=[1440,1472]
best=[]
start=time.time()
for seed,outer,kind,j in rows:
    r=np.random.RandomState(int(seed)).randint(0,2**32,size=1472+n,dtype=np.uint32)
    u=(r & np.uint32(0xffffff)).astype(np.float64)/8388608.-1.
    for off in offsets:
        v=u[off:off+n]
        score=float(v@t)/np.linalg.norm(v)
        if len(best)<12 or score>best[-1][0]:
            best.append((score,int(seed),int(outer),int(kind),int(j),off))
            best.sort(reverse=True)
            best=best[:12]
print("Search seconds:",time.time()-start)
print("Best candidates, then held-out correlation:")
for row in best:
    score,seed,outer,kind,j,off=row
    r=np.random.RandomState(seed).randint(0,2**32,size=off+30720,dtype=np.uint32)[off:]
    u=(r & np.uint32(0xffffff)).astype(np.float64)/8388608.-1.
    ww=w.ravel()[n:]
    held=float(u[n:]@ww)/(np.linalg.norm(u[n:])*np.linalg.norm(ww))
    print(row,held)
np.save("/work/compound_seed_best.npy",np.asarray(best))

c=np.asarray(W["conv1_w"]).sum(axis=(2,3))
b=np.asarray(W["conv1_b"])
mu=np.linalg.lstsq(np.column_stack([c,np.ones(32)]),-b,rcond=None)[0]
print("Folded-bias color proxy, standardized RGB and nuisance offset:",mu)
print("Pixel-scale RGB proxy:",(mu[:3]*.25+.5)*255)
print("Residual RMS:",np.sqrt(np.mean((c@mu[:3]+mu[3]+b)**2)))
