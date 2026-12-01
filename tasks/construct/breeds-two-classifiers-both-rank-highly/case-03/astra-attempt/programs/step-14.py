# WHY: Bound arithmetic over the entire allowed input box and prepare probes without evaluating a network.
import numpy as np
A=np.load("/work/answer.npz")
upper=np.full(3,100.0)
largest_accumulator=0.0
for layer in range(1,5):
    w=A[f"c{layer}_w"];b=A[f"c{layer}_b"]
    if layer==1:
        accum=np.einsum('oihw,i->o',np.abs(w),upper)+np.abs(b)
        upper=np.maximum(0,accum)
    else:
        accum=np.einsum('oihw,i->o',np.abs(w),upper)+np.abs(b)
        upper=np.maximum(0,np.einsum('oihw,i->o',np.maximum(w,0),upper)+b)
    largest_accumulator=max(largest_accumulator,float(accum.max()))
    print("c"+str(layer),"box upper bound",float(upper.max()),
          "absolute accumulation bound",float(accum.max()))
flat_upper=np.repeat(upper,64)
accum=np.abs(A["f1_w"])@flat_upper+np.abs(A["f1_b"])
h_upper=np.maximum(0,np.maximum(A["f1_w"],0)@flat_upper+A["f1_b"])
largest_accumulator=max(largest_accumulator,float(accum.max()))
out_bound=np.abs(A["f2_w"])@h_upper+np.abs(A["f2_b"])
largest_accumulator=max(largest_accumulator,float(out_bound.max()))
print("output absolute box bounds",out_bound)
print("largest accumulation bound",largest_accumulator,
      "float32 maximum",np.finfo(np.float32).max)
assert largest_accumulator < 1e20
X=np.zeros((2,3,64,64),dtype=np.float32)
yy,xx=np.mgrid[:64,:64]
for ch in range(3):
    X[1,ch]=100*(2*((yy+xx+ch)%2)-1)
np.save("/work/numerical_probes.npy",X.reshape(2,-1))
