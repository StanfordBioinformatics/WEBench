# WHY: Extend a weight-only initialization search; this does not evaluate or fit network behavior.
import numpy as np, heapq, time
a=np.asarray(W["conv1_w"]).reshape(32,45)
a=a/np.linalg.norm(a,axis=1,keepdims=True)
target=a.ravel(); tn=np.linalg.norm(target)
offsets=np.array([0,128])
inds=offsets[:,None]+np.arange(1440)[None,:]
best=[]; t=time.time()
special=[1234567,12345678,123456789,20240101,20250101,20250401,20250501,
         20250601,20250701,20250801,20250901,20251001,20251101,20251201,
         8675309,3141592,31415926,314159265,2718281,27182818,271828182,
         0xdeadbeef,0xc0ffee,0x12345678,2147483647,4294967295]
for seed in list(range(10000,1000000))+special:
    r=np.random.RandomState(seed).randint(0,2**32,size=1568,dtype=np.uint32)
    x=(r[inds]&0xffffff).astype(np.float64)/16777216.0-0.5
    scores=x@target/(np.linalg.norm(x,axis=1)*tn)
    k=int(np.argmax(scores)); item=(float(scores[k]),int(seed),int(offsets[k]))
    if len(best)<30: heapq.heappush(best,item)
    elif item[0]>best[0][0]: heapq.heapreplace(best,item)
    if scores[k]>0.25:
        print("Strong match:",item)
        break
print("Best extended first-layer matches:",sorted(best,reverse=True))
print("seconds:",time.time()-t)
np.save("/work/extended_seed_scan.npy",np.array(sorted(best,reverse=True)))
