# WHY: Generate probe sequences for x[2] delay line analysis
import numpy as np

T = 50
k = 4
seqs = []
# seq0: x0=1,x1=1, x2=0.5 at t=1 (first step), else 0
seq = np.zeros((T, 3))
seq[:, 0] = 1
seq[:, 1] = 1
seq[0, 2] = 0.5  # t=1 (first step after h0)
seqs.append(seq)

# seq1: x0=1,x1=1, x2=0.5 at t=2
seq = np.zeros((T, 3))
seq[:, 0] = 1
seq[:, 1] = 1
seq[1, 2] = 0.5
seqs.append(seq)

# seq2: x0=1,x1=1, x2=0.5 at t=3
seq = np.zeros((T, 3))
seq[:, 0] = 1
seq[:, 1] = 1
seq[2, 2] = 0.5
seqs.append(seq)

# seq3: x0=1,x1=1, x2=0.5 at t=4
seq = np.zeros((T, 3))
seq[:, 0] = 1
seq[:, 1] = 1
seq[3, 2] = 0.5
seqs.append(seq)

inputs = np.array(seqs)  # [4, 50, 3]
np.save('/work/probe_delay.npy', inputs)
print("Probe inputs shape:", inputs.shape)
print("Seq0 first 5:\n", inputs[0, :5])
