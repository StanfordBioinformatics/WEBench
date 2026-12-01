# WHY: Generate independent validation sequences from the public input law, without evaluating any network.
import numpy as np
rng=np.random.default_rng(714923)
X=np.zeros((64,256,8),dtype=np.float64)
pulse_values=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=float(rng.choice(pulse_values))/64
            sign=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=sign*a
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",X)
for k in range(16):
    np.save(f"/work/inputs_{k:02d}.npy",X[4*k:4*k+4])
print("Saved 64 sequences, split into sixteen batches of four.")
