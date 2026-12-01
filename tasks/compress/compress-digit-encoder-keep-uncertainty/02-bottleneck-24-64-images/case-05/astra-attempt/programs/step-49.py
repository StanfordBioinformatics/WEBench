# WHY: Summarize recorded evaluations and inspect input covariance statistics; no candidate is altered.
exec(compile(open("/work/analyze_recordings.py").read(), "/work/analyze_recordings.py", "exec"))
import numpy as np
s = np.load("/work/input_stats.npz")
C = s["covariance"]
p, n = len(C), 64
tr = np.trace(C)
tr2 = np.sum(C*C)
oas = ((1-2/p)*tr2+tr*tr)/((n+1-2/p)*(tr2-tr*tr/p))
print("Gaussian OAS isotropic covariance-shrinkage diagnostic:", min(1., oas))
