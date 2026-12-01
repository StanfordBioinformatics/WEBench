# WHY: Inspect first-layer filter shapes and the weight-only bias/DC relationship after BN folding.
import numpy as np
w,b=W['conv1_w'],W['conv1_b']
dc=w.sum((2,3))
mu=np.linalg.lstsq(dc,-b,rcond=None)[0]
print('negative bias projection onto channel sums:',mu, "rms residual", np.mean((dc@mu+b)**2)**.5)
print('source luminance kernels')
for i,wi in enumerate(w):
 print(i, ' '.join(str(a) for a in wi.sum(0).round(2)))
