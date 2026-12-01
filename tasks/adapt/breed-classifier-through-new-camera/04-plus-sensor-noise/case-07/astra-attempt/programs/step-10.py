# WHY: Finalize the analytically constructed candidate and verify tensor-level requirements without running a network.
import numpy as np
from pathlib import Path
S=np.load("/work/source_arrays.npz")
C=np.load("/work/analytic_border.npz")
names=[f"conv{i}_{s}" for i in range(1,7) for s in ("w","b")]
names+=["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
assert set(C.files)==set(names)
answer={}
for name in names:
    a=np.asarray(C[name],dtype=np.float64)
    assert a.shape==S[name].shape
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    if name not in ("conv1_w","conv1_b"):
        assert np.array_equal(a,S[name])
    answer[name]=a
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
print("Arrays:",len(answer))
print("Parameters:",sum(a.size for a in answer.values()))
print("Maximum absolute entry:",max(np.max(np.abs(a)) for a in answer.values()))
print("Changed tensors:",[n for n in names if not np.array_equal(answer[n],S[n])])
print("File bytes:",Path("/work/answer.npz").stat().st_size)
