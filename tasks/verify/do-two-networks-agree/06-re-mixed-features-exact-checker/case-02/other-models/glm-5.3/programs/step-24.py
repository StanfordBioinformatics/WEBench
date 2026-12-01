# WHY: compute exact interval bounds for every unpaired layer-1 unit to see if any are dead/always-on
from fractions import Fraction as F
import numpy as np
def toF(a): return F(float(a))
unpA=[9, 44, 47, 62, 134, 137, 148, 152, 179, 205, 213]
unpB=[17, 22, 72, 85, 115, 120, 136, 152, 202, 215, 242]
for N,unp in [("A",unpA),("B",unpB)]:
    print("==",N)
    for i in unp:
        s=sum(abs(toF(W[N+"_W1"][i,j])) for j in range(16))
        b=toF(W[N+"_b1"][i])
        lo=b-s; hi=b+s
        print(f"  unit {i}: lo={float(lo):.4f} hi={float(hi):.4f}", "DEAD" if hi<=0 else ("ALWAYSON" if lo>=0 else "MIXED"))
