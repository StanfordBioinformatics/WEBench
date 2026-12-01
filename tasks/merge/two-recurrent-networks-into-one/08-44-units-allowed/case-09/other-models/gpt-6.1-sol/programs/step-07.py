# WHY: Generate independent validation inputs from the public law, without evaluating any network.
import numpy as np
rng=np.random.default_rng(490172)
N,T=128,256
x=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49)); val=int(rng.integers(-64,65))
            x[i,t:min(T,t+length),ch]=val/64.; t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[i,:,ch]=rng.integers(-a,a+1,size=T)/64.
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*(1 if rng.integers(2) else -1)/64.
            q=rng.random(); b=a if q<.5 else (-a if q<.75 else 0.)
            x[i,t:min(T,t+length),6]=a
            x[i,t:min(T,t+length),7]=b
            t+=length
        else: t+=1
np.save('/work/validation_inputs.npy',x)
np.save('/work/validation_first4.npy',x[:4])
for k in range(16):
    np.save(f'/work/validation8_{k}.npy',x[8*k:8*k+8])
for k in range(8):
    np.save(f'/work/validation16_{k}.npy',x[16*k:16*k+16])
print('Saved',x.shape,'validation set and batches.')
