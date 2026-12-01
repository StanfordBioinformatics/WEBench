# WHY: Save the analytically derived candidate in the required submission schema and verify tensor invariants.
import numpy as np
from pathlib import Path
D=np.load('/work/source_arrays.npz')
C=np.load('/work/camera_analytic.npz')
names=['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
       'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
       'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
assert set(C.files)==set(names)
out={}
for name in names:
    a=np.array(C[name],dtype=np.float64)
    assert a.shape==D[name].shape
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6
    out[name]=a
for name in names[2:]:
    assert np.array_equal(out[name],D[name])
np.savez('/work/answer.npz',**out)
print("Saved:",Path('/work/answer.npz').stat().st_size,"bytes")
print("Arrays:",len(out))
print("Changed arrays:",[n for n in names if not np.array_equal(out[n],D[n])])
print("Maximum magnitude:",max(np.max(np.abs(a)) for a in out.values()))
print("No networks were executed; no photograph agreement was measured.")
