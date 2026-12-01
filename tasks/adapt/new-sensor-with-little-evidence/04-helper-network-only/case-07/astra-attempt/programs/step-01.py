# WHY: Inspect the supplied normalization statistics and coordinate pairs; no network is run.
import numpy as np
from pathlib import Path

print("Arrays:", list(W.keys()))
for name in ["mu", "aux_mu", "planes"]:
    print(name, np.asarray(W[name]))
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
D = np.linalg.inv(Q) @ np.linalg.inv(Q).T
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("New-sensor covariance eigenvalues:", np.linalg.eigvalsh(D))
print("Source covariance:\n", np.round(C, 4))
print("New-sensor covariance:\n", np.round(D, 4))
np.savez("/work/statistics.npz", C=C, D=D)
