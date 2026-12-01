# WHY: Save the MILP witness and optimum, rationalized from solver results alone.
import numpy as np
from fractions import Fraction
R=np.load("/work/milp_result.npz")
x0=R["solution"][:12]
x=np.array([float(Fraction(float(v)).limit_denominator(65536)) for v in x0],dtype=np.float64)
m0=float(R["maximum"][0])
m=float(Fraction(m0).limit_denominator(65536))
assert np.max(np.abs(x-x0))<1e-9
assert abs(m-m0)<1e-9
assert np.all((-1<=x)&(x<=1))
np.savez("/work/answer.npz",maximiser=x,maximum=np.array([m],dtype=np.float64))
print("maximiser:",x.tolist())
print("maximum:",m)
print("solver rationalization changes:",np.max(np.abs(x-x0)),abs(m-m0))
