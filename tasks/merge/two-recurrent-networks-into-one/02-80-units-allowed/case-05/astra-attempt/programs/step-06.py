# WHY: Generate public-law validation inputs only; this code does not evaluate any network.
import numpy as np
rng=np.random.default_rng(413807)
n,T=64,256
X=np.zeros((n,T,8),dtype=np.float64)
pulse_values=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(n):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            X[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=float(rng.choice(pulse_values))/64
            typ=rng.random()
            b=a if typ<.5 else (-a if typ<.75 else 0.)
            X[i,t:min(T,t+length),6]=a
            X[i,t:min(T,t+length),7]=b
            t+=length
        else:
            t+=1
np.save('/work/validation_inputs.npy',X)
for k in range(16):
    np.save(f'/work/probe_{k:02d}.npy',X[4*k:4*k+4])
print('Saved 64 independent 256-step sequences in 16 four-sequence batches.')
