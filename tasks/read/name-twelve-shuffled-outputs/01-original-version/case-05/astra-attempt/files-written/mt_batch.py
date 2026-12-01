
import numpy as np
def first_draws(seeds,n):
    seeds=np.asarray(seeds,dtype=np.uint32)
    state=np.empty((624,len(seeds)),np.uint32)
    state[0]=seeds
    for i in range(1,624):
        x=state[i-1]
        state[i]=np.uint32(1812433253)*(x^(x>>np.uint32(30)))+np.uint32(i)
    out=np.empty((n,len(seeds)),np.uint32)
    for i in range(n):
        j=i%624
        y=(state[j]&np.uint32(0x80000000)) | (state[(j+1)%624]&np.uint32(0x7fffffff))
        state[j]=state[(j+397)%624]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z=state[j].copy()
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        out[i]=z
    return out
