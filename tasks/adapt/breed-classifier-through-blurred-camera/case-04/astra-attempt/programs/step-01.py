# WHY: Inspect the supplied camera kernel and weight statistics without running a network.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
b = np.asarray(W["cam_blur"], dtype=np.float64)
print("cam_blur:", b)
print("sum:", b.sum())
t = np.arange(-5, 6)
print("blur variance per axis:", np.sum(t*t*b))
omega = np.array([0, .1, .2, .3, .4, .5, .6, .75, 1.0])*np.pi
print("frequencies/pi:", omega/np.pi)
print("blur response:", np.cos(omega[:,None]*t) @ b)
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k],dtype=np.float64) for k in W if k != "cam_blur"})
np.save("/work/cam_blur.npy", b)
