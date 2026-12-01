# WHY: Compare outputs already returned by EXECUTE; no network is run or fitted.
import numpy as np
r=np.load("/work/pass_1.npz")
print("Saved keys:",r.files)
a=r["source__outputs"]
b=r["answer__outputs"]
print("Pass 1 maximum absolute discrepancy:",np.max(np.abs(a-b)))
