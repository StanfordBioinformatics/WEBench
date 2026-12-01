# WHY: Inspect the supplied arrays and weight-only spectra without running the encoder.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = {k: np.array(v, copy=True) for k, v in W.items()}
np.savez('/work/source_arrays.npz', **A)
for k, v in A.items():
    print(k, v.shape, 'range', (v.min(), v.max()), 'norm', np.linalg.norm(v))
s = np.linalg.svd(A['W'], compute_uv=False)
print('W singular values:', s)
print('W squared tail fraction at rank 32:', np.sum(s[32:]**2)/np.sum(s**2))
print('Bias percentiles:', np.percentile(A['b'], [0,10,25,50,75,90,100]))
print('Calibration mean image:', A['X_cal'].mean(axis=0).reshape(8,8))
np.save('/work/cal.npy', A['X_cal'])
