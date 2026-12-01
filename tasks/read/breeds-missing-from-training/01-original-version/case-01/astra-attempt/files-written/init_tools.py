
import numpy as np
def initial_uniform(seeds, n=135):
    seeds=np.asarray(seeds,dtype=np.uint32)
    lo=np.empty((n+1,len(seeds)),dtype=np.uint32)
    hi=np.empty((n,len(seeds)),dtype=np.uint32)
    s=seeds.copy()
    lo[0]=s
    for i in range(1,397+n):
        s=np.uint32(1812433253)*(s^(s>>np.uint32(30)))+np.uint32(i)
        if i<=n:
            lo[i]=s
        if i>=397:
            hi[i-397]=s
    y=(lo[:n]&np.uint32(0x80000000))|(lo[1:]&np.uint32(0x7fffffff))
    v=hi^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
    v^=v>>np.uint32(11)
    v^=(v<<np.uint32(7))&np.uint32(0x9d2c5680)
    v^=(v<<np.uint32(15))&np.uint32(0xefc60000)
    v^=v>>np.uint32(18)
    return (v&np.uint32(0xffffff)).astype(np.float32)*(1.0/2**24)-0.5
