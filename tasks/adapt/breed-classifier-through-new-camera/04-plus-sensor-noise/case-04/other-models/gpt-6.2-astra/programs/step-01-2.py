# WHY: Inspect the camera response and weight scales to plan an analytic inverse-camera transformation.
import numpy as np
for k in W:
    a = W[k]
    if k.startswith('cam'):
        print(k, a)
    else:
        print(k, a.shape, tuple(round(float(x), 4) for x in [a.min(), a.max(), np.sqrt(np.mean(a*a))]))
print('mix singular values', np.linalg.svd(W['cam_mix'], compute_uv=False))
h = W['cam_blur']
for w in np.linspace(0, np.pi, 17):
    print('omega/pi', round(w/np.pi, 3), 'H', round(float(np.cos(w*np.arange(-5,6)) @ h), 5))
