# WHY: Generate validation inputs from the public input law; no networks are run here.
import numpy as np
rng=np.random.default_rng(16062026)
N,T=160,256
X=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for j in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            value=int(rng.integers(-64,65))/64
            X[i,t:min(T,t+length),j]=value
            t+=length
    for j in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,j]=rng.integers(-amp,amp+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            partner=amp*float(rng.choice([1,-1,0],p=[.5,.25,.25]))
            X[i,t:min(T,t+length),6]=amp
            X[i,t:min(T,t+length),7]=partner
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for i in range(32):
    np.save(f"/work/inputs_{i:02d}.npy",X[5*i:5*i+5])
print("Saved",X.shape,"and 32 five-sequence batches.")
