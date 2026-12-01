# WHY: Encode the weight-only inferred assignment and verify the supplied arrays
# remain identical. This does not test classifier behavior.
import numpy as np
from scipy.optimize import linear_sum_assignment
assignment=np.array([0,6,4,3,9,5,2,1,11,7,10,8])
names=[
    "American Pit Bull Terrier","Basset Hound","Beagle","Boxer",
    "English Cocker Spaniel","Great Pyrenees","Miniature Pinscher",
    "Newfoundland","Pug","Saint Bernard","Samoyed","Scottish Terrier"
]
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)
rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,assignment)
assert np.isfinite(S).all()
original=np.load("/work/weights_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
for u,j in enumerate(assignment):
    print(u, "->", j, names[j])
print("Saved /work/answer.npz; all supplied arrays unchanged.")
