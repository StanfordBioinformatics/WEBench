# WHY: Copy the prebuilt gate-preserving candidate and generate an independent confirmation set; no weights are fitted or altered.
import numpy as np, shutil
shutil.copyfile("/work/candidate_strict.npz","/work/answer.npz")
rng=np.random.default_rng(20260321)
x=np.zeros((96,256,8),dtype=np.float64)
for i in range(96):
    for c in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            x[i,t:min(t+length,256),c]=rng.integers(-64,65)/64
            t+=length
    for c in range(3,6):
        a=int(rng.integers(16,65))
        x[i,:,c]=rng.integers(-a,a+1,256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))/64*(1 if rng.random()<.5 else -1)
            u=rng.random()
            b=a if u<.5 else (-a if u<.75 else 0)
            x[i,t:min(t+length,256),6]=a
            x[i,t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save("/work/confirmation.npy",x)
for i in range(12):
    np.save(f"/work/conf8_{i:02d}.npy",x[8*i:8*(i+1)])
for i in range(6):
    np.save(f"/work/conf16_{i:02d}.npy",x[16*i:16*(i+1)])
print("Unchanged strict candidate selected; prepared 96 fresh confirmation sequences.")
