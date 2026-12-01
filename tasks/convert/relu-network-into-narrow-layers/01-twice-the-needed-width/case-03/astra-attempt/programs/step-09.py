# WHY: Measure discrepancies in saved EXECUTE outputs; this does not run or fit a network.
import numpy as np
max_abs=0.0
max_rel=0.0
count=0
for i in range(1,6):
    p=np.load(f"/work/pass_{i}.npz")
    a=p["source__outputs"]
    b=p["answer__outputs"]
    err=np.abs(a-b)
    max_abs=max(max_abs,float(err.max()))
    max_rel=max(max_rel,float((err/np.maximum(1,np.abs(a))).max()))
    count+=len(a)
print("Compared inputs:",count,"(32 corners and 8 random interior points)")
print("Maximum absolute discrepancy:",max_abs)
print("Maximum gate-normalized discrepancy:",max_rel)
print("All tested comparisons meet the 1e-5 gate:",max_rel<=1e-5)
