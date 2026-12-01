# WHY: Before final submit, verify the answer matrix format.
import numpy as np
M = np.load('/work/answer.npz')['M']
print(M.shape)
print(M)
print("Rows sum to 1?", np.allclose(M.sum(axis=1), 1.0))
print("Entries are 0/1?", np.all((M == 0.0) | (M == 1.0)))
