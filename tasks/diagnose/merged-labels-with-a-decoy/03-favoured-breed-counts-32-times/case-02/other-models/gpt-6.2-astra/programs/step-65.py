# WHY: Write the inferred class-to-fine-tune-label assignment in the required float64 one-hot format.
import numpy as np
labels=np.array([0,1,9,3,9,8,8,9,8,9,10,8])
M=np.eye(12,dtype=np.float64)[labels]
assert M.shape==(12,12) and np.all(M.sum(1)==1) and np.all((M==0)|(M==1))
np.savez('/work/answer.npz',M=M)
print('row targets',M.argmax(1).tolist())
