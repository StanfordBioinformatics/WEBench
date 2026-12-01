# WHY: Generate independent public-law validation inputs; copy the weight-derived cubic design as the provisional submission.
import numpy as np, shutil
rng=np.random.default_rng(372619)
N=100; T=256
X=np.zeros((N,T,8),dtype=np.float64)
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
            a=int(rng.integers(32,65))*(1 if rng.random()<.5 else -1)/64
            ratio=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,T),6]=a
            X[i,t:min(t+length,T),7]=ratio*a
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",X)
for i in range(20):
    np.save(f"/work/validation_{i:02d}.npy",X[5*i:5*i+5])
shutil.copyfile("/work/cubic49.npz","/work/answer.npz")
print("Saved 100 sequences in 20 five-sequence batches.")
