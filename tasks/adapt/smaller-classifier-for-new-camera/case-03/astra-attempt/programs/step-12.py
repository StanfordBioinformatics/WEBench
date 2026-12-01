# WHY: Bound candidate arithmetic over the entire input domain |x| <= 100; this is interval/norm analysis, not a network run.
import numpy as np, hashlib
A=np.load("/work/answer.npz")
expected={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(64,32,3,3),"c3_b":(64,),
"c4_w":(64,64,3,3),"c4_b":(64,),
"fc_w":(8,64),"fc_b":(8,)
}
assert set(A.files)==set(expected)
for k,shape in expected.items():
    assert A[k].shape==shape and A[k].dtype==np.float64
    assert np.isfinite(A[k]).all()
u=2.0**-23
bound=np.full(3,100.,dtype=np.float64)
for i in range(1,5):
    w=np.abs(A[f"c{i}_w"].astype(np.float32).astype(np.float64))
    b=np.abs(A[f"c{i}_b"].astype(np.float32).astype(np.float64))
    fanin=int(np.prod(w.shape[1:]))
    guard=1/(1-(fanin+8)*u)
    bound=(w.sum((2,3))@bound+b)*guard
    print(f"c{i}: uniform absolute arithmetic bound {bound.max():.6g}")
# ReLU and max-pooling cannot increase these absolute bounds.
# Account conservatively for the global spatial average's summation.
bound*=1/(1-72*u)
w=np.abs(A["fc_w"].astype(np.float32).astype(np.float64))
b=np.abs(A["fc_b"].astype(np.float32).astype(np.float64))
out_bound=(w@bound+b)/(1-72*u)
print("Logit absolute bound:",float(out_bound.max()))
print("Float32 maximum:",float(np.finfo(np.float32).max))
assert out_bound.max()<np.finfo(np.float32).max/1000
print("Schema assertions passed; count:",sum(A[k].size for k in A.files))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
