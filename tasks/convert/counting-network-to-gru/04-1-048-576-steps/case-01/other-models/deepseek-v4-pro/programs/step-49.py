# WHY: Generate constant-sign sequences of length 200 and run EXECUTE to get state and outputs
import numpy as np

T = 200
seqs = []
for x0 in [-1, 1]:
    for x1 in [-1, 1]:
        seq = np.tile([x0, x1, 0.0], (T, 1))
        seqs.append(seq)
inputs = np.array(seqs)
np.save('/work/const_signs_200.npy', inputs)
print("Saved const_signs_200.npy")
