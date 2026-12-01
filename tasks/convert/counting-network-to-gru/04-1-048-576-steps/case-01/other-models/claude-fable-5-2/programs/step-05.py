# WHY: create the first test-input file (8 sequences x 4096 steps: law draws plus stress patterns) for an EXECUTE comparison of source vs candidate
import numpy as np
rng = np.random.default_rng(12345)
k, T = 8, 4096
X = np.zeros((k, T, 3))
def law(T, p0=0.5, p1=0.5):
    x = np.zeros((T,3))
    x[:,0] = np.where(rng.random(T) < p0, 1.0, -1.0)
    x[:,1] = np.where(rng.random(T) < p1, 1.0, -1.0)
    x[:,2] = (2*rng.integers(0,128,size=T) - 127)/128.0
    return x
for i in range(4): X[i] = law(T)
X[4] = law(T); X[4,:,0] = 1.0; X[4,:,1] = -1.0          # constant (+,-): stays in the initial state, increments every step
X[5] = law(T); X[5,:,2] = np.where(rng.random(T)<0.5, 127/128.0, -127/128.0)   # extreme analogue values
X[6] = law(T, 0.8, 0.2)
X[7] = law(T, 0.15, 0.6)
np.save('/work/in1.npy', X)
print(X.shape, X.dtype, X[:2,:3])
