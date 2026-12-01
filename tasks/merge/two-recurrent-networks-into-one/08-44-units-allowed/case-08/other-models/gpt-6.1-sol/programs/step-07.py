# WHY: Generate independent sequences from the public input law for permitted EXECUTE validation; no network is evaluated here.
import numpy as np
rng=np.random.default_rng(137071)
N=96; T=256
x=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            value=int(rng.integers(-64,65))/64
            x[i,t:min(t+length,T),ch]=value
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        x[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))/64
            if rng.random()<0.5:
                amp=-amp
            other=rng.choice([amp,-amp,0.0],p=[0.5,0.25,0.25])
            x[i,t:min(t+length,T),6]=amp
            x[i,t:min(t+length,T),7]=other
            t+=length
        else:
            t+=1
np.save('/work/validation.npy',x)
for i in range(32):
    np.save(f'/work/batch{i:02d}.npy',x[3*i:3*i+3])
print("Saved",x.shape,"and 32 three-sequence batches.")
