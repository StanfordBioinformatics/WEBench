# WHY: Verify the answer.npz format.
import numpy as np
M = np.load('/work/answer.npz')['M']
print(M)
print("Shape:", M.shape)
print("Row sums:", M.sum(axis=1))
print("All entries 0 or 1:", np.all((M==0) | (M==1)))
