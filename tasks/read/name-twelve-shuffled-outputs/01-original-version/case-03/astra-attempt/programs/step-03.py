# WHY: Compare conv1 weights with standard MT19937 initialization sequences.
# This tests a weight-only hypothesis; it does not evaluate the network.
import numpy as np, time
from scipy.linalg import norm
t0 = time.time()
a = W["conv1_w"].reshape(32,45).copy()
a /= np.linalg.norm(a,axis=1,keepdims=True)
a = a.ravel()
seeds = list(range(20000)) + [20240,20250,20260,12345,123456,1234567,12345678,
                            31415,314159,271828,8675309,20240101,20250101,20260101,
                            20250201,20250301,20250401,20250501,20250601,20250701,
                            20250801,20250901,20251001,20251101,20251201]
scores = []
for seed in seeds:
    r = np.random.RandomState(seed).randint(0,2**32,size=a.size,dtype=np.uint32)
    z = (r & 0xffffff).astype(np.float64)/2**24 - .5
    scores.append(np.dot(a,z)/(np.linalg.norm(a)*np.linalg.norm(z)))
scores = np.asarray(scores)
ix = np.argsort(np.abs(scores))[-20:][::-1]
print("Top seed correlations:", [(seeds[i],float(scores[i])) for i in ix])
print("Seconds:", time.time()-t0)
np.savez("/work/seed_scan.npz",seeds=np.array(seeds),scores=scores)
print("breed positions:", np.argmax(W["names_onehot"],axis=1))
