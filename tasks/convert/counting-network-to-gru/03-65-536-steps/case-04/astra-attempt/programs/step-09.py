# WHY: Generate independent edge-case input sequences, without executing or fitting a network.
import numpy as np
T=4096
x=np.zeros((8,T,3),dtype=np.float64)
for i,(a,b) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
    x[i,:,0]=a
    x[i,:,1]=b
    x[i,:,2]=1. if i%2 else -1.
patterns=[
    [(-1,-1),(-1,1),(1,-1),(1,1)],
    [(1,1),(1,-1),(-1,1),(-1,-1)],
    [(-1,1),(1,-1)],
    [(1,1),(-1,-1),(1,1),(1,-1),(-1,1)]]
for i,pattern in enumerate(patterns,4):
    p=np.asarray(pattern)
    x[i,:,:2]=p[np.arange(T)%len(p)]
    x[i,:,2]=np.where(np.arange(T)%2,1.,-1.)
np.save("/work/stress_inputs.npy",x)
print("Saved",x.shape,"boundary/stress inputs.")
