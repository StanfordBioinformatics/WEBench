
import numpy as np
def scan(seeds, target, threshold=.60):
    seeds = np.asarray(seeds, dtype=np.uint32)
    n = len(seeds)
    low = np.empty((46,n),dtype=np.uint32)
    low[0] = seeds
    x = seeds.copy()
    t = np.asarray(target[:45],dtype=np.float32)
    t = t - t.mean()
    t /= np.linalg.norm(t)
    dot = np.zeros(n,dtype=np.float32)
    ss = np.zeros(n,dtype=np.float32)
    su = np.zeros(n,dtype=np.float32)
    for j in range(1,442):
        x = np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(j)
        if j <= 45:
            low[j] = x
        if j >= 397:
            i = j-397
            y = (low[i]&np.uint32(0x80000000)) | (low[i+1]&np.uint32(0x7fffffff))
            z = x ^ (y>>np.uint32(1)) ^ ((y&np.uint32(1))*np.uint32(0x9908b0df))
            z ^= z>>np.uint32(11)
            z ^= (z<<np.uint32(7))&np.uint32(0x9d2c5680)
            z ^= (z<<np.uint32(15))&np.uint32(0xefc60000)
            z ^= z>>np.uint32(18)
            u = (z&np.uint32(0xffffff)).astype(np.float32)/np.float32(8388608.)-1
            dot += u*t[i]
            ss += u*u
            su += u
    corr = dot / np.sqrt(ss-su*su/45)
    idx = np.flatnonzero(corr>threshold)
    return [(float(corr[k]), int(seeds[k])) for k in idx], (float(corr.max()),int(seeds[corr.argmax()]))
