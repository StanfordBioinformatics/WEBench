# WHY: Verify the exact submission schema and bound arithmetic over the entire allowed input box.
# This is interval analysis, not evaluation at any particular input.
import numpy as np, hashlib
p="/work/answer.npz"
z=np.load(p)
expected={
    "c1_w":(16,3,5,5),"c1_b":(16,),
    "c2_w":(32,16,3,3),"c2_b":(32,),
    "c3_w":(48,32,3,3),"c3_b":(48,),
    "c4_w":(64,48,3,3),"c4_b":(64,),
    "fc_w":(10,64),"fc_b":(10,)
}
assert set(z.files)==set(expected)
for k,shape in expected.items():
    assert z[k].shape==shape and z[k].dtype==np.float64
    assert np.isfinite(z[k]).all()
    assert np.isfinite(z[k].astype(np.float32)).all()
print("Schema assertions passed; count:",sum(z[k].size for k in expected))
lo=np.full(3,-100.,dtype=np.float64)
hi=np.full(3,100.,dtype=np.float64)
for layer in range(1,5):
    w=z[f"c{layer}_w"].astype(np.float32).astype(np.float64)
    b=z[f"c{layer}_b"].astype(np.float32).astype(np.float64)
    wp=np.maximum(w,0).sum((2,3))
    wn=np.minimum(w,0).sum((2,3))
    # Including zero in each incoming interval covers spatial zero padding.
    lp=np.minimum(lo,0)
    hp=np.maximum(hi,0)
    low=wp@lp+wn@hp+b
    high=wp@hp+wn@lp+b
    # Conservative margin for float32 accumulation and multiplication.
    magnitude=(wp-wn)@np.maximum(np.abs(lp),np.abs(hp))+np.abs(b)
    margin=1e-3*(magnitude+1)
    lo=np.maximum(0,low-margin)
    hi=np.maximum(0,high+margin)
    print("layer",layer,"conservative absolute bound",float(hi.max()))
    # Max-pooling and averaging preserve these per-channel intervals.
w=z["fc_w"].astype(np.float32).astype(np.float64)
b=z["fc_b"].astype(np.float32).astype(np.float64)
bound=np.abs(w)@np.maximum(np.abs(lo),np.abs(hi))+np.abs(b)
bound=1.001*bound+1e-3
assert bound.max()<np.finfo(np.float32).max/1000
print("logit absolute bound:",float(bound.max()))
print("SHA256:",hashlib.sha256(open(p,"rb").read()).hexdigest())
