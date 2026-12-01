# WHY: Inspect the supplied camera kernel and weight statistics to guide an analytic blur correction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W), list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
b = np.asarray(W["cam_blur"])
print("cam_blur:", b, "sum:", b.sum())
print("blur second moment:", np.dot(b, np.arange(-5,6)**2))
omega = np.linspace(0,np.pi,17)
print("frequencies/pi:", omega/np.pi)
print("blur response:", np.cos(omega[:,None]*np.arange(-5,6))@b)
for k,v in W.items():
    v = np.asarray(v)
    print(k, v.shape, "range", (v.min(),v.max()), "RMS", np.sqrt(np.mean(v*v)))
