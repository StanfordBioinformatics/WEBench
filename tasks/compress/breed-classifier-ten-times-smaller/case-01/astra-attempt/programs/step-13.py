# WHY: Minimize a weight-coefficient reconstruction objective, not an output mismatch.
import sys, time
sys.path.insert(0,"/work")
from pair_design import signed_pair_fit
t=time.time()
signed_pair_fit(iterations=1000)
print("Weight optimization seconds:",round(time.time()-t,2))
