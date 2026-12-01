# WHY: Validate schema, finite weight bounds, and algebraic positivity over the full input interval.
# Interval bounds cover whole regions; no point input or network forward evaluation is used.
import numpy as np
from pathlib import Path
A=np.load("/work/answer.npz")
L=np.load("/work/late_algebra.npz")
M=np.load("/work/design_metadata.npz")
expected={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(48,32,3,3),"c3_b":(48,),
"c4_w":(16,48,1,1),"c4_b":(16,),
"f1_w":(48,1024),"f1_b":(48,),
"f2_w":(10,48),"f2_b":(10,)}
assert set(A.files)==set(expected)
for name,shape in expected.items():
    assert A[name].shape==shape and A[name].dtype==np.float64
    assert np.isfinite(A[name]).all()
k=int(L["nonlinear_count"])
assert np.min(A["c4_w"][k:])>=0 and np.min(A["c4_b"][k:])>=0
assert np.min(A["f1_w"][38:])>=0 and np.min(A["f1_b"][38:])>=0

# Conservative channelwise interval upper bounds, valid including zero padding.
upper=np.full(3,100.)
K=A["c1_w"];b=A["c1_b"]
upper=np.maximum(np.einsum("oiyx,i->o",np.abs(K),upper)+b,0)
print("c1 interval upper maximum",float(upper.max()))
for layer in [2,3,4]:
    K=A[f"c{layer}_w"];b=A[f"c{layer}_b"]
    upper=np.maximum(np.einsum("oiyx,i->o",np.maximum(K,0),upper)+b,0)
    print(f"c{layer} interval upper maximum",float(upper.max()))
upper=np.repeat(upper,64)
upper=np.maximum(np.maximum(A["f1_w"],0)@upper+A["f1_b"],0)
print("f1 interval upper maximum",float(upper.max()))
bound=np.abs(A["f2_w"])@upper+np.abs(A["f2_b"])
print("logit absolute bound maximum",float(bound.max()))
assert np.max(bound)<1e30
print("schema, finiteness, and carrier positivity assertions passed")
print("late weight-tensor loss",float(L["tensor_loss"]))
print("head weight-tensor loss",float(M["head_tensor_error"]))
Path("/work/design.txt").write_text(
    "Weight-only construction; no EXECUTE calls and no photograph evaluation.\n"
    "c1-c3: projected/compressed source feature filters; norm and folded-bias centering.\n"
    "c3 includes an analytical max-pool scale correction and removes source dilation.\n"
    f"c4: {k} localized rectifier prototypes and {16-k} nonnegative affine coordinates.\n"
    "f1: 38 head rectifier prototypes and 10 nonnegative exact affine-carrier units.\n"
    "f2: restricted-class score contrasts in subset order.\n"
    "Measured errors are weight-tensor errors, not accuracy estimates.\n"
    "Photographic agreement and the grading threshold remain unverified.\n"
)
