
import numpy as np
def early_score(seeds,target):
    seeds=np.asarray(seeds,dtype=np.uint32)
    n=len(target)
    assert n<227
    early=np.empty((n+1,len(seeds)),np.uint32)
    x=seeds.copy();tmp=np.empty_like(x);early[0]=x
    for i in range(1,397):
        np.right_shift(x,np.uint32(30),out=tmp)
        np.bitwise_xor(x,tmp,out=tmp)
        np.multiply(tmp,np.uint32(1812433253),out=x)
        np.add(x,np.uint32(i),out=x)
        if i<=n:early[i]=x
    dot=np.zeros(len(seeds),np.float64)
    sq=np.zeros(len(seeds),np.float64)
    for j in range(n):
        i=j+397
        np.right_shift(x,np.uint32(30),out=tmp)
        np.bitwise_xor(x,tmp,out=tmp)
        np.multiply(tmp,np.uint32(1812433253),out=x)
        np.add(x,np.uint32(i),out=x)
        y=(early[j]&np.uint32(0x80000000))|(early[j+1]&np.uint32(0x7fffffff))
        z=x^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        z^=z>>np.uint32(11)
        z^=(z<<np.uint32(7))&np.uint32(0x9d2c5680)
        z^=(z<<np.uint32(15))&np.uint32(0xefc60000)
        z^=z>>np.uint32(18)
        f=(z&np.uint32(0xffffff)).astype(np.float64)/16777216.-.5
        dot+=f*target[j];sq+=f*f
    return dot/np.sqrt(sq)
