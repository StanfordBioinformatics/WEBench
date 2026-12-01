# WHY: Write the selected weights-only design in the exact submission schema
# and verify shapes, float64 types, finiteness, and magnitude limits.
import numpy as np
import hashlib
src=np.load("/work/sensitive_candidate.npz")
shapes={"conv6_w":(12,128,7,1),"conv6_b":(12,),
        "fc1_w":(128,12),"fc1_b":(128,)}
answer={}
assert set(src.files)==set(shapes)
for name,shape in shapes.items():
    a=np.array(src[name],dtype=np.float64,copy=True)
    assert a.shape==shape
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    answer[name]=a
np.savez("/work/answer.npz",**answer)
for name,a in answer.items():
    print(name,a.shape,a.dtype,"max magnitude",np.max(np.abs(a)))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("No network evaluations or photograph accuracy tests were performed.")
