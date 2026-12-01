# WHY: Final diagnostics from saved EXECUTE results, plus weight-only schema, magnitude, and domain-bound checks.
import runpy
import numpy as np
runpy.run_path("/work/summarize_results.py")
p=np.load("/work/answer.npz")
expected={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
assert set(p.files)==set(expected)
for name,shape in expected.items():
    x=p[name]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
    print(name,"shape",x.shape,"max magnitude",float(np.max(np.abs(x))))
z=np.load("/work/source_arrays.npz")
L=p["V"][-12:]; shift=p["d"][-12:]
lower=np.maximum(L,0)@z["lo"]+np.minimum(L,0)@z["hi"]+shift
print("minimum certified affine-carrier preactivation over box",float(lower.min()))
print("distinct probed calibration indices",len(np.unique(np.load("/work/probe_order.npy")[:392])))
