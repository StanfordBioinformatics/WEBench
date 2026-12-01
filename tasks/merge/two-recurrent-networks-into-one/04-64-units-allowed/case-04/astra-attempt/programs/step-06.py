# WHY: Generate independent validation inputs from the stated law, without evaluating any network.
import numpy as np
rng=np.random.default_rng(368125)
n=128; T=256
X=np.zeros((n,T,8),dtype=np.float64)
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
            a=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            b=a*rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(T,t+length),6]=a
            X[i,t:min(T,t+length),7]=b
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for b in range(n//4):
    np.save(f"/work/inputs_{b:02d}.npy",X[4*b:4*b+4])
print("Saved",X.shape,"and 32 batches of four sequences.")
