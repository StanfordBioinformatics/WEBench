import numpy as np
def first_mt(seeds, n=90):
    seeds=np.asarray(seeds,dtype=np.uint32)
    early=np.empty((n+1,len(seeds)),dtype=np.uint32)
    late=np.empty((n,len(seeds)),dtype=np.uint32)
    cur=seeds.copy()
    early[0]=cur
    with np.errstate(over='ignore'):
        for i in range(1,397+n):
            cur=np.uint32(1812433253)*(cur^(cur>>np.uint32(30)))+np.uint32(i)
            if i<=n: early[i]=cur
            if i>=397: late[i-397]=cur
    v=(early[:-1]&np.uint32(0x80000000))|(early[1:]&np.uint32(0x7fffffff))
    y=late^(v>>np.uint32(1))^((v&np.uint32(1))*np.uint32(0x9908b0df))
    y^=y>>np.uint32(11)
    y^=(y<<np.uint32(7))&np.uint32(0x9d2c5680)
    y^=(y<<np.uint32(15))&np.uint32(0xefc60000)
    y^=y>>np.uint32(18)
    return y
