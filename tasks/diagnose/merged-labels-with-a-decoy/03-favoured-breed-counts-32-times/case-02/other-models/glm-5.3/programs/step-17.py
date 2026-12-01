# WHY: Build M from the diagnosis: all three groups merged; group A (0,1,3,10) into unit 1
# (American Pit Bull Terrier), group B (2,4,7,9) into unit 9 (Sphynx), group C (5,6,8,11)
# into unit 8 (Samoyed). Evidence: fc1_w row-mean drift correlation with kept-row-minus-group-mean
# (+0.36/+0.55/+0.49), fc2 row-sum gaps (+1.98/+3.28/+1.87), turf-mean signs (one positive,
# three negative per group), and the implied-baseline row-sum spread test; all channels were
# validated 36/36 on a surrogate reproducing the stated fine-tune (raw fc2_b biases only 33%,
# so they were discarded). Save answer.npz.
import numpy as np
M = np.zeros((12,12))
for c,l in [(0,1),(1,1),(3,1),(10,1),
            (2,9),(4,9),(7,9),(9,9),
            (5,8),(6,8),(8,8),(11,8)]:
    M[c,l] = 1.0
assert (M.sum(1)==1).all() and set(np.unique(M))=={0.0,1.0}
np.savez('/work/answer.npz', M=M.astype(np.float64))
print(M.astype(int))
print("row sums ok:", M.sum(1))
