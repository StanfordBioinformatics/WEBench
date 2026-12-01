# WHY: Inspect weight-derived right-hand metrics, including spatially smoothed first-layer weights.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load('/work/source_weights.npz')
V=w['W1']; M=w['W2']; O=(np.eye(10)-np.ones((10,10))/10)@w['W3']
metrics={'identity':np.eye(128),'W1':V@V.T}
for sigma in [0.7,1.2,2.0,3.0]:
    F=gaussian_filter(V.reshape(128,28,28),(0,sigma,sigma),mode='reflect').reshape(128,784)
    metrics[f'smooth{sigma}']=F@F.T
G=V@V.T
metrics['W1power2']=G@G
for name,H in metrics.items():
    e,U=np.linalg.eigh(H)
    R=(U*np.sqrt(np.maximum(e,0)))@U.T
    s=np.linalg.svd(M@R,compute_uv=False)
    t=np.linalg.svd(O@M@R,compute_uv=False)
    print(name, 'trace',round(np.trace(H),3),
          'effective_rank',round(np.trace(H)**2/np.sum(H**2),2),
          'W2 weighted rank8 energy',round(np.sum(s[:8]**2)/np.sum(s**2),4),
          'affine output rank8 energy',round(np.sum(t[:8]**2)/np.sum(t**2),4),
          'small output sv',np.round(t[6:9],3))
np.savez('/work/right_metrics_raw.npz',**metrics)
