# WHY: Summarize only cached EXECUTE measurements and inspect the submission's weights and format.
exec(compile(open("/work/summarize_validation.py").read(),"/work/summarize_validation.py","exec"))
import numpy as np
A=np.load("/work/answer.npz")
expected={"V":(92,128),"d":(92,),"C":(12,92),"e":(12,)}
assert set(A.files)==set(expected)
for name,shape in expected.items():
    t=A[name]
    assert t.shape==shape and t.dtype==np.float64
    assert np.isfinite(t).all() and np.max(np.abs(t))<=1e12
    print(name,t.shape,t.dtype,"max magnitude",np.max(np.abs(t)))
