# WHY: Save exact dyadic representations of the MILP optimum and witness; no network evaluation.
import numpy as np
R=np.load("/work/milp_witness.npz")
x=np.rint(R["maximiser"]*64.0)/64.0
m=np.rint(R["maximum"]*32768.0)/32768.0
print("Witness rounding change:",np.max(np.abs(x-R["maximiser"])))
print("Objective rounding change:",np.max(np.abs(m-R["maximum"])))
assert x.shape==(12,) and m.shape==(1,)
assert np.all((-1<=x)&(x<=1)) and np.all(np.isfinite(m))
np.savez("/work/answer.npz",maximiser=x.astype(np.float64),maximum=m.astype(np.float64))
print("maximiser:",x.tolist())
print("maximum:",m.tolist())
