# WHY: Analyze stored EXECUTE results and verify submitted weights, source immutability, and box positivity algebraically.
import numpy as np
from pathlib import Path
exec(compile(open("/work/summarize.py").read(),"/work/summarize.py","exec"))
assert Path("/work/answer.npz").read_bytes()==Path("/work/candidate_box_v2.npz").read_bytes()
r=np.load("/work/answer.npz")
expected={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
assert set(r.files)==set(expected)
for k,shape in expected.items():
    assert r[k].shape==shape and r[k].dtype==np.float64
    assert np.isfinite(r[k]).all() and (np.abs(r[k])<=1e12).all()
    print(k,"shape",r[k].shape,"dtype",r[k].dtype,"max magnitude",np.abs(r[k]).max())
V=r["V"][-12:]; d=r["d"][-12:]
lower=np.maximum(V,0)@W["box_lo"]+np.minimum(V,0)@W["box_hi"]+d
print("affine-carrier box lower bounds",lower)
assert np.all(lower>0)
old=np.load("/work/source_copy.npz")
assert all(np.array_equal(old[k],W[k]) for k in old.files)
print("Submission equals tested candidate; source weights and box are unchanged.")
