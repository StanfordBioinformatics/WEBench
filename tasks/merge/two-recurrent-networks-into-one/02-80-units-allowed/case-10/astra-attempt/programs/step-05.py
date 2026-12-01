# WHY: Generate independent validation inputs from the stated input law; no network is evaluated here.
import numpy as np
rng=np.random.default_rng(901730)
X=np.zeros((80,256,8),dtype=np.float64)
pulse_values=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            value=int(rng.integers(-64,65))/64
            X[i,t:min(256,t+length),ch]=value
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=float(rng.choice(pulse_values))/64
            factor=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(256,t+length),6]=a
            X[i,t:min(256,t+length),7]=factor*a
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",X)
for b in range(16):
    np.save(f"/work/validation_{b:02d}.npy",X[5*b:5*b+5])
print("Saved 80 sequences and 16 batches of five.")
