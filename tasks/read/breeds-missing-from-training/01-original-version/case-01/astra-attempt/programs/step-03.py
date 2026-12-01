# WHY: Search for a retained initialization fingerprint by comparing conv1
# with MT19937-based uniform random tensors (PyTorch's usual CPU uniform mapping).
import numpy as np, time
w = W["conv1_w"].reshape(32,45)
wn = w / np.linalg.norm(w,axis=1,keepdims=True)
target = wn.ravel()
target /= np.linalg.norm(target)
seeds = list(range(65536))
seeds += [123456,1234567,12345678,123456789,314159,271828,8675309,
          20240101,20250101,20260101,20250301,20250701,20250501,
          13371337,0xdeadbeef,0xc0ffee]
best=[]
start=time.time()
for seed in seeds:
    r = np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
    v = (r & 0xffffff).astype(np.float64)*(1.0/2**24)-0.5
    score = float(v@target/np.linalg.norm(v))
    if len(best)<20 or score>best[-1][0]:
        best.append((score,seed))
        best.sort(reverse=True)
        best=best[:20]
print("Best normalized conv1 correlations (score, seed):")
print(best)
print("Seconds:",time.time()-start)
np.savez("/work/init_scan.npz",best=np.array(best))
