# WHY: Generate comprehensive probe sequences to reverse-engineer source network
import numpy as np

T = 10
seqs = []
signs = [(1,1), (1,-1), (-1,1), (-1,-1)]

# All 4 constant sequences (length 10)
for s in signs:
    x = np.zeros((T,3))
    x[:,0] = s[0]; x[:,1] = s[1]
    seqs.append(x)

# All 16 transitions: for each prev sign, each next sign, make sequence of length 3: prev, next, next.
for s1 in signs:
    for s2 in signs:
        x = np.zeros((T,3))
        x[0,0] = s1[0]; x[0,1] = s1[1]
        x[1,0] = s2[0]; x[1,1] = s2[1]
        x[2:,0] = s2[0]; x[2:,1] = s2[1]
        seqs.append(x)

# Sequences to test counter: (1,1) for 10 steps, then change to (-1,-1) to see reset
x = np.zeros((T,3))
x[:,0] = 1; x[:,1] = 1
x[5:,0] = -1; x[5:,1] = -1
seqs.append(x)

# (1,1) with x2 pulse at various times
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1
x[0,2] = 0.5
seqs.append(x)
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1
x[1,2] = -0.5
seqs.append(x)

# (-1,-1) constant with x2 pulse
x = np.zeros((T,3)); x[:,0]=-1; x[:,1]=-1
x[2,2] = 0.8
seqs.append(x)

# Random sequence (but deterministic for reproducibility)
np.random.seed(777)
x = np.zeros((T,3))
x[:,:2] = np.random.choice([-1,1], size=(T,2))
x[:,2] = (2*np.random.randint(0, 128, size=T) - 127) / 128.0
seqs.append(x)

batch = np.stack(seqs, axis=0)
print("Batch shape:", batch.shape)
np.save('/work/full_probe2.npy', batch)
