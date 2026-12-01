# WHY: Write the required answer using rational reconstruction of the global MILP result.
import numpy as np
from fractions import Fraction
r=np.load("/work/milp_result.npz")
raw_x=r["solution"][:12]
raw_m=float(r["maximum"])
x=np.array([float(Fraction(float(v)).limit_denominator(2**20))
            for v in raw_x],dtype=np.float64)
m=float(Fraction(raw_m).limit_denominator(2**20))
assert np.max(np.abs(x-raw_x)) < 1e-9
assert abs(m-raw_m) < 1e-9
assert np.all((-1 <= x) & (x <= 1))
np.savez("/work/answer.npz",
         maximiser=x,
         maximum=np.array([m],dtype=np.float64))
print("maximiser:",x.tolist())
print("maximum:",m)
print("exact reconstructed maximum:",Fraction(m))
print("MILP upper bound:",float(r["dual_bound"]))
