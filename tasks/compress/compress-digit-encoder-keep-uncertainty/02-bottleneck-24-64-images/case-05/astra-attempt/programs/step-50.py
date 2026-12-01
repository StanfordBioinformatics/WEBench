# WHY: Prepare diagnostic inputs without evaluating a network, and preserve calibration recordings separately.
import numpy as np
import sys
sys.path.insert(0, "/work")
from analyze_recordings import recordings

np.savez("/work/cal_recordings.npz", **recordings())
X = np.asarray(W["X_cal"])
cov = np.load("/work/input_stats.npz")["covariance"]
rng = np.random.default_rng(20260510)
indices = rng.choice(len(X), size=32, replace=False)
noise = rng.standard_normal((32,64)) * (.25*np.sqrt(np.maximum(np.diag(cov),0)))
Z = np.round(16*np.clip(X[indices]+noise, 0, 1))/16
np.savez("/work/stress_inputs.npz", inputs=Z, original_indices=indices)
np.save("/work/stress0.npy", Z[:16])
np.save("/work/stress1.npy", Z[16:])
print("Diagnostic pixel RMS perturbation:", np.sqrt(np.mean((Z-X[indices])**2)))
