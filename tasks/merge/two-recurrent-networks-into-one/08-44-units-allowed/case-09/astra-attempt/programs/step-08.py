# WHY: Generate validation inputs from the stated law, without evaluating any network or changing the frozen weights.
import numpy as np
rng=np.random.default_rng(808731)
X=np.zeros((80,256,8),dtype=np.float64)
for s in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49)); value=int(rng.integers(-64,65))/64
            X[s,t:min(t+length,256),ch]=value; t+=length
    for ch in range(3,6):
        amplitude=int(rng.integers(16,65))
        X[s,:,ch]=rng.integers(-amplitude,amplitude+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            value=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            mode=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[s,t:min(t+length,256),6]=value
            X[s,t:min(t+length,256),7]=value*mode
            t+=length
        else:t+=1
np.save('/work/validation_all.npy',X)
for i in range(16):np.save(f'/work/validate_{i:02d}.npy',X[5*i:5*i+5])
print('Saved 80 independent length-256 sequences in 16 batches of five.')
