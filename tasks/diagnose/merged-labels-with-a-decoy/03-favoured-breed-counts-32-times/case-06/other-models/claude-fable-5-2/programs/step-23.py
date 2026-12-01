# WHY: Write the answer matrix M (all three groups merged: A -> Staffordshire Bull Terrier (11), B -> Basset Hound (2), C -> Bombay (4)) and save it.
import numpy as np
M = np.zeros((12,12), dtype=np.float64)
target = {0:11, 1:11, 5:11, 11:11,   2:2, 3:2, 7:2, 8:2,   4:4, 6:4, 9:4, 10:4}
for c,l in target.items():
    M[c,l] = 1.0
assert (M.sum(1)==1).all()
np.savez("/work/answer.npz", M=M)
d = np.load("/work/answer.npz")
print(d.files, d["M"].shape, d["M"].dtype)
print(d["M"].astype(int))
