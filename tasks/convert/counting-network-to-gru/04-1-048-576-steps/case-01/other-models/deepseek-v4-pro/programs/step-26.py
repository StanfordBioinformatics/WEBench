# WHY: Generate sequences of constant sign combos and save to file for EXECUTE
import numpy as np

T = 200  # enough to see patterns
seqs = []
for x0 in [-1, 1]:
    for x1 in [-1, 1]:
        seq = np.tile([x0, x1, 0.0], (T, 1))
        seqs.append(seq)
inputs = np.array(seqs)  # [4, T, 3]
print(inputs.shape)
np.save('/work/const_signs.npy', inputs)
