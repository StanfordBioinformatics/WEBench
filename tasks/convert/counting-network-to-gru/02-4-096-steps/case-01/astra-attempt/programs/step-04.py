# WHY: Generate permitted test inputs only; this does not execute either network.
import numpy as np
rng = np.random.default_rng(928471)
x = np.empty((16,4096,3), dtype=np.float64)
x[:,:,:2] = 2*rng.integers(0,2,size=(16,4096,2))-1
x[:,:,2] = (2*rng.integers(0,128,size=(16,4096))-127)/128
np.save("/work/random_a.npy", x[:8])
np.save("/work/random_b.npy", x[8:])

# Additional domain-boundary inputs, fixed independently of network behavior.
s = np.empty((8,4096,3),dtype=np.float64)
for i in range(8):
    if i < 4:
        s[i,:,0] = 1 if i&1 else -1
        s[i,:,1] = 1 if i&2 else -1
    else:
        t = np.arange(4096)
        s[i,:,0] = 2*((t//(i-3))%2)-1
        s[i,:,1] = 2*((t//(i-2))%2)-1
    s[i,:,2] = (-1.0 if i%2 == 0 else 1.0)
np.save("/work/boundaries.npy",s)
print("Saved two batches of eight random-law sequences and eight boundary sequences.")
