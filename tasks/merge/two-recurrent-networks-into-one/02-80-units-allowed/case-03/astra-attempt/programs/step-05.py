# WHY: Generate validation inputs from the public law only; this code does not run any network.
import numpy as np
rng=np.random.default_rng(612407)
N,T=128,256
x=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            value=int(rng.integers(-64,65))/64
            x[i,t:min(T,t+length),ch]=value
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        x[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            mult=rng.choice([1,-1,0],p=[.5,.25,.25])
            x[i,t:min(T,t+length),6]=amp
            x[i,t:min(T,t+length),7]=amp*mult
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",x)
np.save("/work/first4.npy",x[:4])
for j in range(N//8):
    np.save(f"/work/validation_{j:02d}.npy",x[8*j:8*j+8])
print("Saved 128 sequences in sixteen batches, plus an initial four-sequence batch.")
