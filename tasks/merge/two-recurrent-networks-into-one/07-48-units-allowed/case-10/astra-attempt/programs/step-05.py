# WHY: Generate validation sequences from the public input law without running networks or fitting parameters.
import numpy as np
rng=np.random.default_rng(901273)
n,T=100,256
X=np.zeros((n,T,8),dtype=np.float64)
for i in range(n):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            value=int(rng.integers(-64,65))/64
            X[i,t:min(T,t+length),ch]=value
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*(1 if rng.random()<0.5 else -1)/64
            mode=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(T,t+length),6]=amp
            X[i,t:min(T,t+length),7]=mode*amp
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",X)
for j in range(20):
    np.save(f"/work/validation_{j:02d}.npy",X[j*5:(j+1)*5])
print("Saved 100 sequences in 20 batches of 5.")
