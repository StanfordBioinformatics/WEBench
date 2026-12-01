# WHY: generate 5 fresh lawful validation sequences with a new seed for a final robustness check
import numpy as np
rng=np.random.default_rng(987654321)
def gen_sequences(n,T,rng):
    X=np.zeros((n,T,8))
    for i in range(n):
        for c in range(3):
            t=0
            while t<T:
                L=int(rng.integers(8,49)); val=int(rng.integers(-64,65))/64.0
                e=min(t+L,T); X[i,t:e,c]=val; t=e
        for c in range(3,6):
            m=int(rng.integers(16,65)); X[i,:,c]=rng.integers(-m,m+1,size=T)/64.0
        t=0
        while t<T:
            if rng.random()<1/24:
                dur=int(rng.integers(1,4))
                mag=int(rng.integers(32,65)); sgn=1 if rng.random()<0.5 else -1
                a=sgn*mag/64.0; uu=rng.random()
                v7=a if uu<0.5 else (-a if uu<0.75 else 0.0)
                e=min(t+dur,T); X[i,t:e,6]=a; X[i,t:e,7]=v7; t=e
            else:
                t+=1
    return X
Xf=gen_sequences(5,256,rng)
np.save('/work/val2_inputs.npy',Xf)
print('fresh validation inputs saved',Xf.shape,'range',Xf.min(),Xf.max())
