# WHY: Generate additional validation inputs from the public law, without evaluating or fitting any network.
import numpy as np
rng=np.random.default_rng(802517)
for batch in range(4):
    x=np.zeros((5,256,8),dtype=np.float64)
    for i in range(5):
        for ch in range(3):
            t=0
            while t<256:
                length=int(rng.integers(8,49))
                x[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
                t+=length
        for ch in range(3,6):
            a=int(rng.integers(16,65))
            x[i,:,ch]=rng.integers(-a,a+1,256)/64
        t=0
        while t<256:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=rng.integers(32,65)*rng.choice([-1,1])/64
                mode=rng.choice([1,-1,0],p=[.5,.25,.25])
                x[i,t:min(t+length,256),6]=a
                x[i,t:min(t+length,256),7]=a*mode
                t+=length
            else:
                t+=1
    np.save(f'/work/validation_{batch}.npy',x)
print('Saved four batches of five independent sequences.')
a=np.load('/work/answer.npz'); b=np.load('/work/linear_merge.npz')
print('Submission unchanged:',all(np.array_equal(a[k],b[k]) for k in a.files))
