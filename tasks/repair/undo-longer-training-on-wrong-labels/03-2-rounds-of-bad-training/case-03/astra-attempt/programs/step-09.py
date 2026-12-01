# WHY: Save the selected analytic repair in the required schema and verify its numerical constraints.
import numpy as np
src=np.load("/work/repair_contrast.npz")
expected={"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}
answer={}
for name,shape in expected.items():
    a=np.array(src[name],dtype=np.float64,copy=True)
    assert a.shape==shape
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    answer[name]=a
np.savez("/work/answer.npz",**answer)
out=np.load("/work/answer.npz")
assert set(out.files)==set(expected)
print("Saved /work/answer.npz")
for name in expected:
    print(name,out[name].shape,out[name].dtype,"maxabs",np.max(np.abs(out[name])))
print("Total entries:",sum(out[k].size for k in expected))
print("Edit ranks:",np.linalg.matrix_rank(out["U1"]@out["V1"]),np.linalg.matrix_rank(out["U2"]@out["V2"]))
keep=[1,2,6,7]
assert np.array_equal((out["U2"]@out["V2"])[keep],np.zeros((4,129)))
print("Unaffected output-weight and output-bias rows are exactly unchanged.")
