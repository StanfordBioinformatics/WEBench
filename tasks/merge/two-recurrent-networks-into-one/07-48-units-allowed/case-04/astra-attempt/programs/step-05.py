# WHY: Generate evaluation inputs from the public law; no network is run or fitted here.
import numpy as np
rng=np.random.default_rng(831073)
N=200; T=256
X=np.zeros((N,T,8),dtype=np.float64)
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            X[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            sign=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(T,t+length),6]=amp
            X[i,t:min(T,t+length),7]=sign*amp
            t+=length
        else:
            t+=1
np.save("/work/eval_inputs.npy",X)
for i in range(0,N,5):
    np.save(f"/work/eval_{i//5:02d}.npy",X[i:i+5])
print("Saved",N,"evaluation sequences in batches of five.")
