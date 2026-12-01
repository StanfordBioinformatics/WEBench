
import numpy as np
def prefix_candidates(seeds, v):
    n = len(seeds)
    first = np.empty((181,n),dtype=np.uint32)
    x = np.asarray(seeds,dtype=np.uint32)
    first[0] = x
    total = np.zeros(n)
    def draw(k,x,first):
        y=(first[k]&np.uint32(0x80000000))|(first[k+1]&np.uint32(0x7fffffff))
        z=x^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        return (z&np.uint32(0xffffff)).astype(np.float64)/2**23-1
    for i in range(1,442):
        x=np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(i)
        if i<=180: first[i]=x
        if i>=397:
            k=i-397
            total+=v[k]*draw(k,x,first)
    keep=np.flatnonzero(total/np.sqrt(15)>.25)
    if len(keep)==0: return np.empty(0,dtype=np.uint32),np.empty(0)
    seeds=seeds[keep]
    x=x[keep]
    first=first[:,keep]
    total=total[keep]
    for i in range(442,577):
        x=np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(i)
        k=i-397
        total+=v[k]*draw(k,x,first)
    score=total/(4*np.sqrt(15))
    keep=np.flatnonzero(score>.4)
    return seeds[keep],score[keep]
