# WHY: Generate 5 fresh sequences (new seed) for a final validation of the chosen candidate
# against both sources A and B.
import numpy as np
rng=np.random.default_rng(777)
def gen_seq(rng,T):
    x=np.zeros((T,8))
    for c in range(3):
        t=0
        while t<T:
            L=int(rng.integers(8,49)); v=int(rng.integers(-64,65))/64.
            x[t:min(t+L,T),c]=v; t+=L
    for c in range(3,6):
        a=int(rng.integers(16,65))/64.
        vals=np.round(rng.uniform(-a,a,T)*64)/64.
        x[:,c]=np.clip(vals,-a,a)
    t=0
    while t<T:
        if rng.random()<1/24:
            L=int(rng.integers(1,4)); a=int(rng.integers(32,65))/64.
            if rng.random()<0.5: a=-a
            u=rng.random(); v7=a if u<0.5 else (-a if u<0.75 else 0.)
            for s_ in range(t,min(t+L,T)): x[s_,6]=a; x[s_,7]=v7
            t+=L
        else: t+=1
    return x
X3=np.stack([gen_seq(rng,256) for _ in range(5)])
np.save('/work/inputs3.npy', X3)
print("saved", X3.shape)
