# WHY: Compare candidates using saved EXECUTE outputs only; do not change their weights.
import numpy as np
Y=np.load('/work/pass_1.npz')['source__outputs']; N=2.46139150146327
for p in range(4,8):
    F=np.load(f'/work/pass_{p}.npz')
    key=[k for k in F.files if k.endswith('__outputs')][0]
    Z=F[key]
    e2=np.mean((Z-Y)**2,axis=1)/N**2
    upper=np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(len(e2)))
    print(key,'relative RMS',np.sqrt(e2.mean()),'RMS upper',upper,
          'max',np.sqrt(e2.max()),'agreements',np.sum(Z.argmax(1)==Y.argmax(1)),
          'per-vector',np.round(np.sqrt(e2),5))
