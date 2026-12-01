# WHY: find constant units (zero W1 rows), print their biases, and compare some A-only vs B-only L2 expressions
from fractions import Fraction as F
import numpy as np
def toF(a): return F(float(a))
for N in ["A","B"]:
    zr=[i for i in range(256) if np.all(W[N+"_W1"][i]==0)]
    print(N,"units with all-zero W1 row:", zr)
    for i in zr: print("   ",i,"bias", toF(W[N+"_b1"][i]))
