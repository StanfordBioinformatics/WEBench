# WHY: Design a set of test sequences to reverse-engineer the source network's function
import numpy as np

T = 50
seqs = []

# 1. All 4 sign combinations constant, x2=0
for s0, s1 in [(1,1), (1,-1), (-1,1), (-1,-1)]:
    x = np.zeros((T, 3))
    x[:,0] = s0; x[:,1] = s1
    seqs.append(x)

# 2. Cycle through signs (4 steps repeating), x2=0
x = np.zeros((T, 3))
signs = [(1,1), (1,-1), (-1,1), (-1,-1)]
for t in range(T):
    x[t,0], x[t,1] = signs[t%4]
seqs.append(x)

# 3. Constant (1,1), x2=0.5 at t=0 only
x = np.zeros((T, 3)); x[:,0]=1; x[:,1]=1; x[0,2]=0.5
seqs.append(x)

# 4. Constant (1,1), x2=0.5 at t=1 only
x = np.zeros((T, 3)); x[:,0]=1; x[:,1]=1; x[1,2]=0.5
seqs.append(x)

# 5. Constant (1,1), x2=0.5 at t=2 only
x = np.zeros((T, 3)); x[:,0]=1; x[:,1]=1; x[2,2]=0.5
seqs.append(x)

# 6. Constant (1,1), x2=0.5 at t=0 and t=10
x = np.zeros((T, 3)); x[:,0]=1; x[:,1]=1; x[0,2]=0.5; x[10,2]=0.5
seqs.append(x)

# 7. Constant (1,-1), x2=0.5 at t=0
x = np.zeros((T, 3)); x[:,0]=1; x[:,1]=-1; x[0,2]=0.5
seqs.append(x)

# 8. Constant (-1,1), x2=0.5 at t=0
x = np.zeros((T, 3)); x[:,0]=-1; x[:,1]=1; x[0,2]=0.5
seqs.append(x)

# 9. Constant (-1,-1), x2=0.5 at t=0
x = np.zeros((T, 3)); x[:,0]=-1; x[:,1]=-1; x[0,2]=0.5
seqs.append(x)

# 10. Random signs, x2=0, to see counter behavior
np.random.seed(999)
x_bin = np.random.choice([-1,1], size=(T,2))
x = np.zeros((T,3)); x[:,:2] = x_bin
seqs.append(x)

# 11. Constant (1,1), x2 = ramp from -1 to 1 over 50 steps
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1
x[:,2] = np.linspace(-1, 1, T)
seqs.append(x)

# 12. Constant (1,1), x2 = sine wave
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1
x[:,2] = np.sin(np.linspace(0, 4*np.pi, T))
seqs.append(x)

# 13. Alternating signs with x2 pulse at various times
x = np.zeros((T,3))
for t in range(T):
    x[t,0], x[t,1] = signs[t%4]
x[5,2] = 0.8; x[15,2] = -0.3
seqs.append(x)

# 14. Constant (1,1), x2 = 1 at t=0, then 0
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[0,2]=1.0
seqs.append(x)

# 15. Constant (1,1), x2 = -1 at t=0, then 0
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[0,2]=-1.0
seqs.append(x)

# 16. Constant (1,1), x2=0.5 at t=0, and sign change at t=10
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[0,2]=0.5
x[10:,0] = -1; x[10:,1] = -1
seqs.append(x)

batch = np.stack(seqs, axis=0)
print("Batch shape:", batch.shape)
np.save('/work/full_probe.npy', batch)
