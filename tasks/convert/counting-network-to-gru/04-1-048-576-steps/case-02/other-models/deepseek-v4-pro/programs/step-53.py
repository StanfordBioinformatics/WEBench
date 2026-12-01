# WHY: Test source network response to x2 at different steps
import numpy as np

# Generate simple test sequences
T = 20
seqs = []

# x2 at step 0
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[0,2]=0.5
seqs.append(x)

# x2 at step 1
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[1,2]=0.5
seqs.append(x)

# x2 at step 2
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[2,2]=0.5
seqs.append(x)

# x2 at step 5
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[5,2]=0.5
seqs.append(x)

# x2 at step 0 and step 3
x = np.zeros((T,3)); x[:,0]=1; x[:,1]=1; x[0,2]=0.8; x[3,2]=-0.4
seqs.append(x)

batch = np.stack(seqs, axis=0)
np.save('/work/x2_test.npy', batch)
print("Saved")
