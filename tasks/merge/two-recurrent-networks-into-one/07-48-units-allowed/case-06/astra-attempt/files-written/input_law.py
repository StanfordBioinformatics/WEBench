
import numpy as np
def generate(n, seed, T=256):
    rng=np.random.default_rng(seed)
    x=np.zeros((n,T,8),dtype=np.float64)
    for i in range(n):
        for ch in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                x[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
                t+=length
        for ch in range(3,6):
            a=int(rng.integers(16,65))
            x[i,:,ch]=rng.integers(-a,a+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=int(rng.integers(32,65))*(1 if rng.integers(2) else -1)/64
                kind=rng.random()
                b=a if kind<0.5 else (-a if kind<0.75 else 0)
                x[i,t:min(t+length,T),6]=a
                x[i,t:min(t+length,T),7]=b
                t+=length
            else:
                t+=1
    return x
