# WHY: Save the counterexample already measured by EXECUTE, with valid unused certificate arrays.
import numpy as np
x=np.load("/work/witness_batch_03.npy")[2].copy()
assert x.shape==(16,) and np.all(np.isfinite(x))
assert np.all(x>=-1) and np.all(x<=1)
answer={
    "verdict":np.array([0.0],dtype=np.float64),
    "x":x.astype(np.float64),
}
for prefix in ("a","b"):
    answer[prefix+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[prefix+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[prefix+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.save("/work/final_input.npy",x[None,:])
print("Saved keys:",list(answer))
print("x =",[float(v) for v in x])
print("Pass-4 measured difference =",abs(162.4423540719863-164.07957722944047))
