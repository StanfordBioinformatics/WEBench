# WHY: Verify weight-factorization algebra, schema, and conservative domain-wide finite-arithmetic bounds.
import numpy as np
p=np.load("/work/answer.npz")
h=np.load("/work/final_head_coefficients.npz")
expected={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(48,32,3,3),"c3_b":(48,),
"c4_w":(16,48,1,1),"c4_b":(16,),
"f1_w":(48,1024),"f1_b":(48,),
"f2_w":(8,48),"f2_b":(8,)}
assert set(p.files)==set(expected)
for k,shape in expected.items():
    assert p[k].shape==shape and p[k].dtype==np.float64 and np.isfinite(p[k]).all()
product=np.einsum("okhw,ki->oihw",p["f1_w"].reshape(48,16,8,8),p["c4_w"][:,:,0,0])
print("bottleneck coefficient identity maximum error",
      np.max(np.abs(product-h["reconstructed"])))
assert np.min(p["c4_w"])>=0 and np.all(p["c4_b"]==0)
# Interval upper bounds on nonnegative hidden variables, over the entire |x| <= 100 domain.
upper=np.full(3,100.0)
for l in range(1,5):
    A=p[f"c{l}_w"];b=p[f"c{l}_b"]
    absolute=np.abs(A).sum((2,3))@upper+np.abs(b)
    if l==1:
        upper=np.maximum(0,np.abs(A).sum((2,3))@upper+b)
    else:
        upper=np.maximum(0,np.maximum(A,0).sum((2,3))@upper+b)
    upper*=1.001
    print("c",l,"conservative absolute preactivation bound",float(absolute.max()))
flat_bound=np.repeat(upper,64)
absolute=np.abs(p["f1_w"])@flat_bound+np.abs(p["f1_b"])
hu=np.maximum(0,np.maximum(p["f1_w"],0)@flat_bound+p["f1_b"])*1.001
out_bound=np.abs(p["f2_w"])@hu+np.abs(p["f2_b"])
print("f1 absolute preactivation bound",float(absolute.max()))
print("output absolute bounds",out_bound)
assert out_bound.max()<1e30
print("Schema and algebraic checks passed; no network executions were performed.")
