# WHY: Test answer.npz on 9 inputs (1 zero + 8 rand) to verify behavior.
import numpy as np

zero = np.zeros((1, 3, 64, 64), dtype=np.float64)
rand8 = np.load('/work/rand8.npy')
inputs = np.concatenate([zero, rand8], axis=0)
np.save('/work/test9.npy', inputs)
print("Saved 9 test inputs")
