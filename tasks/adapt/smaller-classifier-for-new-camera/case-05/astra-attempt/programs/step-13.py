# WHY: Bound arithmetic magnitudes over the full input box, not evaluate any particular input.
import numpy as np
A=np.load("/work/answer.npz")
lo=np.full(3,-100.,dtype=np.float64)
hi=np.full(3,100.,dtype=np.float64)
largest=100.
for i in range(1,5):
    w=A[f"c{i}_w"]; b=A[f"c{i}_b"]
    wp=np.maximum(w,0).sum((2,3)); wn=np.minimum(w,0).sum((2,3))
    # Include padding zeros in the channelwise domain.
    lp=np.minimum(lo,0); hp=np.maximum(hi,0)
    lower=wp@lp+wn@hp+b
    upper=wp@hp+wn@lp+b
    absolute_sum=np.abs(w).sum((2,3))@np.maximum(np.abs(lp),np.abs(hp))+np.abs(b)
    largest=max(largest,float(absolute_sum.max()))
    lo=np.maximum(lower,0);hi=np.maximum(upper,0)
    # ReLU and max-pooling preserve these enclosing channelwise bounds.
    print(f"c{i}: maximum absolute accumulation bound {absolute_sum.max():.6g}")
w=A["fc_w"];b=A["fc_b"]
bound=np.abs(w)@np.maximum(np.abs(lo),np.abs(hi))+np.abs(b)
largest=max(largest,float(bound.max()))
print("Logit absolute bound:",bound.max())
print("Largest arithmetic bound:",largest)
print("Float32 overflow margin:",np.finfo(np.float32).max/largest)
assert largest < 1e30
assert len(A.files)==10 and all(A[k].dtype==np.float64 and np.isfinite(A[k]).all() for k in A.files)
