# WHY: Test approximate shared initialization fingerprints without assuming exact bias cancellation.
import numpy as np,time,heapq
z=np.load("/work/source_weights.npz"); A=z["W1"]
corners=np.array([0,27,756,783])
obs=A[:,corners];obs=obs-obs.mean(axis=1,keepdims=True)
seeds=list(range(256))+[333,444,555,666,777,888,999,1000,1111,1234,1337,1729,2023,2024,2025,2026,3141,4096,4321,5678,9999,10000,12345,54321,314159,271828,123456,1234567,20240101,20250101,20250201,20250301,20250401,20250501,20250601,20250701,20250801,20250901,20251001,20251101,20251201]
ranks=[];start=time.time();n=100001
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=n+9408,dtype=np.uint32)
    u=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    errors=np.empty((n,12))
    for j in range(12):
        q=np.stack([u[j*784+c:j*784+c+n] for c in corners],axis=1)
        q=q-q.mean(axis=1,keepdims=True)
        errors[:,j]=np.mean((q-obs[j])**2,axis=1)
    scores=np.partition(errors,8,axis=1)[:,:9].mean(axis=1)
    k=int(np.argmin(scores));score=float(scores[k])
    ranks.append((score,seed,k,np.sqrt(errors[k])))
ranks.sort(key=lambda t:t[0])
print("elapsed",time.time()-start)
for score,seed,k,err in ranks[:20]:
    print("RMS",score**.5,"seed",seed,"offset",k,"row_RMS",np.round(err,6))
np.savez("/work/approx_seed_search.npz",scores=[t[0] for t in ranks],seeds=[t[1] for t in ranks],
         offsets=[t[2] for t in ranks],errors=[t[3] for t in ranks])
