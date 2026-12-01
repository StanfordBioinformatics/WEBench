# WHY: Verify tensor finiteness and bound all arithmetic over the entire |input| <= 100 domain using absolute weight sums.
import numpy as np
a=np.load("/work/answer.npz")
expected={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(64,32,3,3),"c3_b":(64,),
"c4_w":(64,64,3,3),"c4_b":(64,),
"fc_w":(8,64),"fc_b":(8,)
}
assert set(a.files)==set(expected)
for k,shape in expected.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all()
bound=np.full(3,100.)
for l in range(1,5):
    bound=np.abs(a[f"c{l}_w"]).sum((2,3))@bound+np.abs(a[f"c{l}_b"])
    print("layer",l,"conservative absolute bound",float(bound.max()))
bound=np.abs(a["fc_w"])@bound+np.abs(a["fc_b"])
assert bound.max()<np.finfo(np.float32).max/100
print("logit absolute bound",float(bound.max()))
print("total scalar parameters",sum(a[k].size for k in a.files))
print("schema, dtype, finiteness, and conservative overflow checks passed")
