# WHY: The LP relaxation (in the exact certificate parameterization) gives candidate points where D could be large. Probe the two LP-optimal x vectors and small random perturbations of them via EXECUTE.
import numpy as np
x1=np.load('/work/lp_x_1.npy')
xm1=np.load('/work/lp_x_-1.npy')
rng=np.random.default_rng(9)
pts=[x1,xm1]
for _ in range(3):
    pts.append(np.clip(x1+rng.uniform(-0.15,0.15,16),-1,1))
for _ in range(3):
    pts.append(np.clip(xm1+rng.uniform(-0.15,0.15,16),-1,1))
pts=np.array(pts)
np.save('/work/lpprobe.npy',pts)
print(np.round(pts,3))
