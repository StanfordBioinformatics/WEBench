# WHY: Compare weights against candidate PRNG initializations; no inputs or activations are computed.
import numpy as np, time, heapq
f=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
print("fc1 row norms:", np.round(np.linalg.norm(f,axis=1),4))
print("fc1 biases:", np.round(W["fc1_b"],5))
print("fc2 column norms:", np.round(np.linalg.norm(v,axis=0),4))
count=0
for i in range(1,7):
    n=W[f"conv{i}_w"].size; b=W[f"conv{i}_b"].size; count+=n
    print("conv",i,n,b,"cumulative weights",count)
np.savez("/work/weight_inspect.npz", **{k:np.asarray(v) for k,v in W.items()})
a=np.asarray(W["conv1_w"]).reshape(32,-1)
a=a/np.linalg.norm(a,axis=1,keepdims=True)
flat=a.ravel()
best=[]
t=time.time()
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
    x=(r & 0xffffff).astype(np.float64)/16777216.0-0.5
    score=float(x@flat)/np.linalg.norm(x)/np.linalg.norm(flat)
    if len(best)<20: heapq.heappush(best,(score,seed))
    elif score>best[0][0]: heapq.heapreplace(best,(score,seed))
print("Best low-24-bit uniform matches:", sorted(best,reverse=True))
print("seconds:",time.time()-t)
np.save("/work/init_seed_scan.npy",np.array(sorted(best,reverse=True)))
