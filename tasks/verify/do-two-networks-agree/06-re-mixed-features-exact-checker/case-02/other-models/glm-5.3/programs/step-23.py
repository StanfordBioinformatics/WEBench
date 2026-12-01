# WHY: examine unpaired mixed layer-1 units: their exact affine expressions and relationships
from fractions import Fraction as F
import numpy as np
def toF(a): return F(float(a))
unpA_mixed=[62,137,152,179]
unpB_mixed=[22,72,115,120,152,242]
def expr(N,i):
    return ([toF(W[N+"_W1"][i,j]) for j in range(16)], toF(W[N+"_b1"][i]))
for i in unpA_mixed:
    c,b=expr("A",i)
    print("A",i,"b=",b, [str(v) for v in c])
print()
for j in unpB_mixed:
    c,b=expr("B",j)
    print("B",j,"b=",b, [str(v) for v in c])
