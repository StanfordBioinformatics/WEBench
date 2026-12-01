# WHY: Create diagnostic input sequences (valid: signs in {-1,+1}, x2 in [-1,1])
# to probe the source network through EXECUTE: constant signs reveal counters and
# static logic; distinctive x2 values reveal the delay line and registers.
import numpy as np
T = 1024
def ct(t):  # distinctive, in [-1,1)
    return ((37*t + 11) % 256)/255.0*2 - 1
seqs = []
# constant-sign, x2=0
for s0 in (+1,-1):
    for s1 in (+1,-1):
        seqs.append(np.tile([s0,s1,0.0],(T,1)))
# constant-sign, x2 = ct(t)
for s0 in (+1,-1):
    for s1 in (+1,-1):
        x = np.zeros((T,3)); x[:,0]=s0; x[:,1]=s1
        x[:,2] = [ct(t) for t in range(1,T+1)]
        seqs.append(x)
# alternating signs
x = np.zeros((T,3)); x[:,0]=1.0; x[:,1]=[(-1)**(t+1) for t in range(1,T+1)]; seqs.append(x)
x = np.zeros((T,3)); x[:,0]=[(-1)**(t+1) for t in range(1,T+1)]; x[:,1]=1.0; seqs.append(x)
x = np.zeros((T,3)); x[:,0]=[(-1)**(t+1) for t in range(1,T+1)]; x[:,1]=[(-1)**(t+1) for t in range(1,T+1)]
x[:,2]=[ct(t) for t in range(1,T+1)]; seqs.append(x)
# LCG random signs + ct
state=12345; signs=[]; 
for t in range(T):
    state = (1103515245*state+12345) % 2**31
    r = state/2**31
    signs.append((+1 if r<0.5 else -1, +1 if (r*1000)%1<0.5 else -1))
x = np.zeros((T,3))
for t in range(T):
    x[t,0]=signs[t][0]; x[t,1]=signs[t][1]; x[t,2]=ct(t+1)
seqs.append(x)
A = np.array(seqs)
print("shape", A.shape, "x2 range", A[:,:,2].min(), A[:,:,2].max())
np.save('/work/probe1.npy', A.astype(np.float64))
print("saved; first rows of seq5:", A[5,:4])
