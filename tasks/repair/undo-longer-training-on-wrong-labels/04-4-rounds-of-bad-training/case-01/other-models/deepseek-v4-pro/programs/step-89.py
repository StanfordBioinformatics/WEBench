# WHY: Run EXECUTE on answer.npz with the 9 test inputs (1 zero + 8 rand) to evaluate logit balance and prediction diversity.
# First, ensure test9.npy exists.
import numpy as np
import os
if not os.path.exists('/work/test9.npy'):
    zero = np.zeros((1, 3, 64, 64), dtype=np.float64)
    rand8 = np.load('/work/rand8.npy')
    inputs = np.concatenate([zero, rand8], axis=0)
    np.save('/work/test9.npy', inputs)
    print("Saved test9.npy")
else:
    print("test9.npy already exists")
