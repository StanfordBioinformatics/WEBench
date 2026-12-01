# WHY: Systematic testing to reverse-engineer the source network
import numpy as np

# Test 1: All four sign combinations, each for a few steps, with x2=0, to see output 0 pattern and hidden states
T = 8
seqs = []
# Each sequence: one sign combination repeated
for s0, s1 in [(1,1), (1,-1), (-1,1), (-1,-1)]:
    x = np.zeros((T, 3))
    x[:, 0] = s0
    x[:, 1] = s1
    seqs.append(x)

# Test 2: Cycle through sign combinations to see transitions
x_cycle = np.zeros((T, 3))
signs = [(1,1), (1,-1), (-1,1), (-1,-1)]
for t in range(T):
    x_cycle[t, 0], x_cycle[t, 1] = signs[t % 4]
seqs.append(x_cycle)

# Test 3: Fixed signs, varying x2 at step 1 only, then hold
for s0, s1 in [(1,1), (1,-1)]:
    x = np.zeros((T, 3))
    x[:, 0] = s0
    x[:, 1] = s1
    x[0, 2] = 0.5  # x2 only at step 1
    seqs.append(x)

# Test 4: Varying x2 at different steps
x = np.zeros((T, 3))
x[:, 0] = 1
x[:, 1] = 1
x[1, 2] = 0.25  # step 2
x[3, 2] = -0.5  # step 4
seqs.append(x)

batch = np.stack(seqs, axis=0)
print("Batch shape:", batch.shape)
np.save('/work/rev_inputs.npy', batch)
