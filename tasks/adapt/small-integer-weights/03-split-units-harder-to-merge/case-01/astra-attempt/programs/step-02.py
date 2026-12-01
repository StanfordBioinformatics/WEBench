# WHY: Use ReLU's positive homogeneity to normalize first-layer rows and merge identical units, using weights only.
import numpy as np
from fractions import Fraction
S = np.load("/work/source_weights.npz")
B1 = np.column_stack([S["W1"], S["b1"]])
P1 = np.array([
    [5,0,0,-3,-6,7],
    [-7,0,3,-2,-2,-2],
    [-1,0,-1,0,-2,1],
    [2,-2,2,1,2,2],
    [-2,5,0,2,-5,1],
    [-1,0,-1,0,-2,1],
    [-7,0,3,-2,-2,-2],
    [-2,-1,2,0,0,-2],
    [-2,1,0,2,0,1],
], dtype=np.float64)
s1 = (B1*P1).sum(1)/(P1*P1).sum(1)
group = np.array([0,1,2,3,4,2,1,5,6])
unique = np.array([0,1,2,3,4,7,8])
C2 = np.zeros((8,7))
for i in range(9):
    C2[:,group[i]] += S["W2"][:,i]*s1[i]
B2 = np.column_stack([C2, S["b2"]])
np.set_printoptions(precision=12, suppress=True, linewidth=180)
print("First-layer scales:", s1)
print("First-layer reconstruction residual:", np.max(np.abs(B1-s1[:,None]*P1)))
print("Merged second-layer augmented rows:\n", B2)
for i,row in enumerate(B2):
    pivot = np.max(np.abs(row))
    print("row", i, "normalized", row/pivot)
    print("rational ratios", [str(Fraction(float(v/pivot)).limit_denominator(10000)) for v in row])
print("Scaled output layer:\n",S["W3"]/S["out_scale"][:,None])
print("Scaled output bias:",S["b3"]/S["out_scale"])
np.savez("/work/reduced_stage1.npz", P1=P1[unique], s1=s1, group=group, B2=B2)
