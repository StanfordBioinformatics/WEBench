# WHY: Normalize and merge second-layer units algebraically, then inspect the output coefficients for integrality.
import numpy as np
from fractions import Fraction
S = np.load("/work/source_weights.npz")
R = np.load("/work/reduced_stage1.npz")
P2 = np.array([
    [-3,-3,-6,0,2,0,9,0],
    [5,-5,0,-3,-3,0,12,-5],
    [0,1,-4,7,1,2,-7,2],
    [6,-6,9,-18,-6,7,18,-6],
    [-6,2,-12,12,-2,3,-21,-4],
    [0,-1,0,0,0,0,-3,1],
    [0,1,-4,7,1,2,-7,2],
    [6,-6,9,-18,-6,7,18,-6],
],dtype=np.float64)
s2 = (R["B2"]*P2).sum(1)/(P2*P2).sum(1)
group = np.array([0,1,2,3,4,5,2,3])
C3 = np.zeros((3,6))
for i in range(8):
    C3[:,group[i]] += S["W3"][:,i]/S["out_scale"]*s2[i]
np.set_printoptions(precision=15, suppress=True, linewidth=180)
print("Second-layer scales:",s2)
print("Second-layer reconstruction residual:",np.max(np.abs(R["B2"]-s2[:,None]*P2)))
print("Reduced output weights:\n",C3)
print("Rational output weights:", [[str(Fraction(float(v)).limit_denominator(10000)) for v in row] for row in C3])
print("Distance to integers:",np.max(np.abs(C3-np.rint(C3))))
np.savez("/work/reduced_stage2.npz",P1=R["P1"],P2=P2[:6],C3=C3,s2=s2,group=group)
