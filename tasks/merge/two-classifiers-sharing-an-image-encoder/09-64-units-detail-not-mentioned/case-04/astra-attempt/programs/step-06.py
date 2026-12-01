# WHY: Measure numerical differences using EXECUTE results only; no network evaluation or fitting.
import numpy as np
R=np.load("/work/pass_1.npz")
print("Saved result keys:",R.files)
C=R["answer__outputs"]
for i,name in enumerate(["A","B"]):
    source=R[name+"__outputs"]
    merged=C[:,7*i:7*(i+1)]
    print(name,"max absolute logit difference:",float(np.max(np.abs(source-merged))))
    print(name,"matching predictions:",int(np.sum(np.argmax(source,axis=1)==np.argmax(merged,axis=1))),"of",len(source))
D=np.load("/work/answer.npz")
expected={"fc1_w":(64,128),"fc1_b":(64,),"fc2_w":(14,64),"fc2_b":(14,)}
assert set(D.files)==set(expected)
for k,shape in expected.items():
    assert D[k].shape==shape and D[k].dtype==np.float64
    assert np.isfinite(D[k]).all() and np.max(np.abs(D[k]))<=1e6
print("Submission schema assertions passed.")
