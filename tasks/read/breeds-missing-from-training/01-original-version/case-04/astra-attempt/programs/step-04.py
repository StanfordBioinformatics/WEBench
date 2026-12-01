# WHY: Extend the weight-only initialization comparison using vectorized MT19937 arithmetic, with a self-check against NumPy.
import numpy as np, time
a = np.asarray(W["conv1_w"]).reshape(32,45)
a = a / np.linalg.norm(a, axis=1, keepdims=True)
v = a.ravel()
def mt_prefix_scores(seeds, return_draws=False):
    n = len(seeds)
    first = np.empty((181,n), dtype=np.uint32)
    x = np.asarray(seeds, dtype=np.uint32)
    first[0] = x
    total = np.zeros(n)
    draws = [] if return_draws else None
    for i in range(1, 577):
        x = np.uint32(1812433253) * (x ^ (x >> np.uint32(30))) + np.uint32(i)
        if i <= 180:
            first[i] = x
        if i >= 397:
            k = i-397
            y = (first[k] & np.uint32(0x80000000)) | (first[k+1] & np.uint32(0x7fffffff))
            z = x ^ (y >> np.uint32(1)) ^ ((y & np.uint32(1))*np.uint32(0x9908b0df))
            z ^= z >> np.uint32(11)
            z ^= (z << np.uint32(7)) & np.uint32(0x9d2c5680)
            z ^= (z << np.uint32(15)) & np.uint32(0xefc60000)
            z ^= z >> np.uint32(18)
            u = (z & np.uint32(0xffffff)).astype(np.float64) / 2**23 - 1
            total += v[k]*u
            if return_draws:
                draws.append(u)
    if return_draws:
        return np.asarray(draws)
    return total / (4*np.sqrt(15))

testseeds = [0,1,42,123,99999]
got = mt_prefix_scores(np.asarray(testseeds), True)
for j,s in enumerate(testseeds):
    raw = np.random.RandomState(s).randint(0,2**32,size=180,dtype=np.uint32)
    ref = (raw & np.uint32(0xffffff)).astype(np.float64)/2**23-1
    assert np.array_equal(got[:,j],ref)
print("MT19937 self-check passed")

start = time.time()
leaders = []
verified = []
for startseed in range(100000, 1000000, 16384):
    seeds = np.arange(startseed, min(startseed+16384,1000000), dtype=np.uint32)
    scores = mt_prefix_scores(seeds)
    top = np.argpartition(scores,-3)[-3:]
    leaders.extend((float(scores[j]),int(seeds[j])) for j in top)
    for j in np.flatnonzero(scores > .4):
        seed = int(seeds[j])
        raw = np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
        u = (raw & np.uint32(0xffffff)).astype(np.float64)/2**23-1
        verified.append((float(v@u/(32*np.sqrt(15))),seed,float(scores[j])))
leaders.sort(reverse=True)
verified.sort(reverse=True)
print("seconds", time.time()-start)
print("Top prefix correlations:", leaders[:10])
print("Full comparisons for prefix > .4:", verified[:20])
np.savez("/work/init_scan_large.npz", leaders=np.asarray(leaders[:20]), verified=np.asarray(verified))
