import numpy as np
rng=np.random.default_rng(12345)
def gen_sequences(n, T, rng):
    X=np.zeros((n,T,8))
    for i in range(n):
        # channels 0,1,2: piecewise constant controls
        for c in range(3):
            t=0
            while t<T:
                L=rng.integers(8,49)
                val=rng.choice(np.arange(-64,65))/64.0
                X[i,t:min(t+L,T),c]=val
                t+=L
        # channels 3,4,5: bounded random inputs
        for c in range(3,6):
            a=rng.choice(np.arange(16,65))/64.0
            vals=rng.integers(-int(a*64), int(a*64)+1)/64.0
            X[i,:,c]=vals
        # channels 6,7: correlated pulses
        t=0
        while t<T:
            if rng.random()<1/24:
                dur=rng.integers(1,4)
                a=rng.choice(np.concatenate([np.arange(-64,-31),np.arange(32,65)]))/64.0
                ch7=rng.random()
                v7 = a if ch7<0.5 else (-a if ch7<0.75 else 0.0)
                end=min(t+dur,T)
                X[i,t:end,6]=a
                X[i,t:end,7]=v7
                t=end
            else:
                t+=1
    return X
X=gen_sequences(4,256,rng)
np.save('/work/test_inputs.npy',X)
print(X.shape, X.min(), X.max())
