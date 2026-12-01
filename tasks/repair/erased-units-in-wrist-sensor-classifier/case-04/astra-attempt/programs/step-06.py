# WHY: Identify exact initialization traces and search PRNG streams; all comparisons are to weight tensors.
import numpy as np,time
w=np.load("/work/source_weights.npz")
A,C=w["W1"],w["W3"]
bound=float(np.float32(1/np.sqrt(96)))
u=(A+bound)/(2*bound)*2**24
r=np.rint(u)
rf=np.minimum.reduce([np.abs((np.float64(bound*2)*(r+off)/2**24-bound).astype(np.float32).astype(float)-A) for off in [-1,0,1]])
matches=(rf==0)&(np.abs(A)<=bound)
idx=np.where(matches.all(1))[0]
print("FMA-compatible untouched W1 rows",idx)
print("best match fractions",sorted(enumerate(matches.mean(1)),key=lambda t:-t[1])[:15])
# Exact low-24-bit signature from an untouched W3 row.
signature=np.rint((C[124]+.25)*2**25).astype(np.uint32)
print("signature",signature[:4])
start=time.time(); found=[]
seeds=list(range(1000))+[1234,12345,123456,2024,2025,2026,31415,314159,271828,202401,202501,202601,8675309]
length=1_000_000
for seed in seeds:
    rng=np.random.RandomState(seed)
    raw=rng.randint(0,2**32,size=length,dtype=np.uint32)&0xffffff
    positions=np.flatnonzero(raw==signature[0])
    for p in positions:
        if p+16<=length and np.array_equal(raw[p:p+16],signature):
            found.append((seed,int(p),int(p-124*16-36176)))
            print("MATCH",found[-1])
print("seconds",time.time()-start,"matches",found)
np.savez("/work/init_trace.npz",untouched_W1=idx,signature=signature,matches=np.array(found,dtype=np.int64).reshape(-1,3))
