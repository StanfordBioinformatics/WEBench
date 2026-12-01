# WHY: create a second test-input file (8 new law sequences x 4096 steps, first-step symbols forced to cover all four start symbols incl. (-,-)) for another source-vs-candidate EXECUTE comparison
import numpy as np
rng = np.random.default_rng(987654321)
k, T = 8, 4096
X = np.zeros((k, T, 3))
X[:,:,0] = np.where(rng.random((k,T)) < 0.5, 1.0, -1.0)
X[:,:,1] = np.where(rng.random((k,T)) < 0.5, 1.0, -1.0)
X[:,:,2] = (2*rng.integers(0,128,size=(k,T)) - 127)/128.0
first = [(-1,-1),(1,1),(-1,1),(1,-1),(-1,-1),(1,1),(-1,1),(1,-1)]
for i,(a,b) in enumerate(first): X[i,0,0] = a; X[i,0,1] = b
# sequence 7: constant (-,-) after the first step (cycles through all four states)
X[7,1:,0] = -1.0; X[7,1:,1] = -1.0
np.save('/work/in2.npy', X)
print(X.shape, X[:, 0, :])
