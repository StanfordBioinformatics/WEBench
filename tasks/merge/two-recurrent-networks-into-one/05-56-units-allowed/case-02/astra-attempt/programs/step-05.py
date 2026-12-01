# WHY: Generate validation inputs only, following the public input law; no network is run here.
import numpy as np
rng=np.random.default_rng(20260915)
N=160; T=256
X=np.zeros((N,T,8),dtype=np.float64)
pulse_values=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=float(rng.choice(pulse_values))/64
            relation=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,T),6]=a
            X[i,t:min(t+length,T),7]=relation*a
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for b in range(N//5):
    np.save(f"/work/inputs_{b:02d}.npy",X[5*b:5*b+5])
print("Saved",X.shape,"and 32 batches of five sequences.")
