# WHY: Validate stored tensor algebra and bound float32 magnitudes for all |x| <= 100.
# These are interval/norm bounds, not hidden activations for any specific input.
import numpy as np, hashlib
a=dict(np.load("/work/answer.npz"))
m=np.load("/work/final_maps.npz")
g=np.load("/work/geometry_bounded_head.npz")
assert len(a)==24
assert sum(v.size for v in a.values())==33436
assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in a.values())
assert np.allclose(a["stem_w"],m["k0"],rtol=0,atol=1e-13)
for j in range(1,6):
    composed=a[f"pw{j}_w"]*a[f"dw{j}_w"][:,0][None,:,:,:]
    err=np.max(np.abs(composed-m[f"k{j}"]))
    assert err<1e-11
    assert np.array_equal(a[f"pw{j}_b"],m[f"b{j}"])
    print("Block",j,"stored factor consistency error",float(err))

u=2.0**-24
def gamma(n):
    return (n*u)/(1-n*u)
def cast(v):
    return np.asarray(v,dtype=np.float32).astype(np.float64)
def conv_bound(w,b,ib,depthwise=False):
    w=np.abs(cast(w)); b=np.abs(cast(b))
    if depthwise:
        ob=w.sum((1,2,3))*ib+b
        terms=w.shape[2]*w.shape[3]+1
    else:
        ob=w.sum((2,3))@ib+b
        terms=w.shape[1]*w.shape[2]*w.shape[3]+1
    return ob*(1+gamma(2*terms+2))

bound=np.full(3,100.0*(1+gamma(8)))
bound=conv_bound(a["stem_w"],a["stem_b"],bound)
print("Stem absolute upper bound",float(bound.max()))
for j in range(1,6):
    bound=conv_bound(a[f"dw{j}_w"],a[f"dw{j}_b"],bound,True)
    print("DW",j,"absolute upper bound",float(bound.max()))
    bound=conv_bound(a[f"pw{j}_w"],a[f"pw{j}_b"],bound)
    print("PW",j,"absolute upper bound",float(bound.max()))
bound*=1+gamma(34)
logit_bound=(np.abs(cast(a["fc_w"]))@bound+np.abs(cast(a["fc_b"])))*(1+gamma(260))
assert np.isfinite(logit_bound).all()
assert logit_bound.max()<np.finfo(np.float32).max/1000
print("All-domain logit magnitude upper bound:",float(logit_bound.max()))
print("Largest stored coefficient:",max(float(np.abs(v).max()) for v in a.values()))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/final_validation.npz",logit_absolute_bounds=logit_bound,
         parameter_count=np.array(33436))
