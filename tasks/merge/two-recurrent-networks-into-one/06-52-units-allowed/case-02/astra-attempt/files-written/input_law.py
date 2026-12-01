
import numpy as np
def inputs(seed,n=16,T=256):
    rng=np.random.default_rng(seed)
    x=np.zeros((n,T,8),dtype=np.float64)
    for i in range(n):
        for ch in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                x[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
                t+=length
        for ch in range(3,6):
            a=int(rng.integers(16,65))
            x[i,:,ch]=rng.integers(-a,a+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=int(rng.integers(32,65))*rng.choice([-1,1])/64
                v=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
                x[i,t:min(T,t+length),6]=a
                x[i,t:min(T,t+length),7]=v*a
                t+=length
            else:
                t+=1
    return x
