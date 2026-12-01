# WHY: Measure discrepancies from saved EXECUTE outputs only; no network evaluations or fitting.
import numpy as np
errors=[]
relative=[]
count=0
for i in range(1,9):
    p=np.load(f"/work/pass_{i}.npz")
    print(f"Pass {i} saved keys:",p.files)
    source=p["source__outputs"]
    target=p["answer__outputs"]
    e=np.abs(target-source)
    errors.append(e)
    relative.append(e/np.maximum(1,np.abs(source)))
    count+=len(source)
E=np.vstack(errors)
R=np.vstack(relative)
print("Total diagnostic inputs:",count)
print("Maximum absolute error by output:",E.max(axis=0))
print("Maximum gate-normalized error:",R.max())
print("Gate-normalized tolerance:",1e-5)
print("All measured comparisons pass:",bool(np.all(R<=1e-5)))
