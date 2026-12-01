# WHY: Inspect the camera and weight scales to plan an analytic inverse-camera transformation.
import numpy as np
for k in W:
    a=W[k]
    if k.startswith('cam'):
        print(k,a)
    else:
        print(k, a.shape, tuple(round(float(x),4) for x in [np.min(a),np.max(a),np.sqrt(np.mean(a*a))]))
print('mix svd',np.linalg.svd(W['cam_mix']))
h=W['cam_blur']
for w in np.linspace(0,np.pi,17):
    print('omega/pi',round(w/np.pi,3),'H',np.round(np.cos(w*np.arange(-5,6))@h,5))
