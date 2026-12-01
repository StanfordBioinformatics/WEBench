# WHY: Measure discrepancies only from saved EXECUTE outputs, without running or fitting either network.
import numpy as np
max_abs = np.zeros(2)
max_rel = np.zeros(2)
count = 0
for p in range(1,6):
    with np.load(f"/work/pass_{p}.npz") as r:
        source = r["source__outputs"]
        target = r["answer__outputs"]
        error = np.abs(target-source)
        max_abs = np.maximum(max_abs,np.max(error,axis=0))
        max_rel = np.maximum(max_rel,np.max(error/np.maximum(1,np.abs(source)),axis=0))
        count += len(source)
print("Inputs compared:",count)
print("Maximum absolute discrepancy per output:",max_abs)
print("Maximum normalized discrepancy per output:",max_rel)
print("Candidate unchanged: /work/answer.npz")
