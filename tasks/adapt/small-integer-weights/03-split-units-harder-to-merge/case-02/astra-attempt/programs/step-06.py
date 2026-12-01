# WHY: Compare outputs already returned by EXECUTE, without running or modifying either network.
import numpy as np
r = np.load("/work/pass_1.npz")
print("Saved result keys:", r.files)
src = r["source__outputs"]
cand = r["answer__outputs"]
print("Pass 1 maximum absolute output discrepancy:", np.max(np.abs(src-cand)))
print("Pass 1 per-output maximum discrepancies:", np.max(np.abs(src-cand),axis=0))
