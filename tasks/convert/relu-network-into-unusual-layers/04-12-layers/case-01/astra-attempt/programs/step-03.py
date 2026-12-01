# WHY: Construct the target from the verified algebraic identities, without network evaluation.
import numpy as np
from itertools import product
s=np.load("/work/source_arrays.npz")
r=np.load("/work/reduction.npz")
W1,b1=s["src_W1"],s["src_b1"]
reps=r["reps"].astype(int)
Ca,Cl,Cb,H=r["Ca"],r["Cl"],r["Cb"],r["H"]
M=float(r["M"])
m=len(reps)
assert m==8

shapes={
 "A1":(6,3),"b1":(6,), "A2":(6,6),"b2":(6,),
 "A3":(6,6),"b3":(6,), "A4":(12,6),"b4":(12,),
 "A5":(16,6),"b5":(16,), "A6":(16,16),"b6":(16,),
 "A7":(8,8),"b7":(8,), "A8":(36,8),"b8":(36,),
 "A9":(18,18),"b9":(18,), "b10":(18,),
 "A11":(6,18),"b11":(6,), "A12":(6,6),"b12":(6,),
 "V":(3,6),"c":(3,)
}
a={k:np.zeros(shape,dtype=np.float64) for k,shape in shapes.items()}
I=np.eye(3)
input_scale=2.**-48
output_scale=2.**-30
triangle_scale=2.**-6

# Softsign is within input_scale*|x|^2 of the identity after decoding.
# The following +/- pairs cancel the even term of Snake exactly in real arithmetic.
a["A1"][:3]=input_scale*I
a["A1"][3:]=-input_scale*I
a["A2"]=np.eye(6)
a["A3"][:3,:3]=.5*I
a["A3"][:3,3:]=-.5*I
a["A3"][3:]=-a["A3"][:3]
a["A4"][:3,:3]=I/(2*input_scale)
a["A4"][:3,3:]=-I/(2*input_scale)
a["b4"][6:]=1.

# Triangle wave equals absolute value throughout the bounded range used here.
a["A5"][:m,:3]=triangle_scale*W1[reps]
a["b5"][:m]=triangle_scale*b1[reps]
shift=np.array([2.,3.,2.])
a["A5"][m:m+3,:3]=triangle_scale*I
a["b5"][m:m+3]=triangle_scale*shift
assert np.max(np.maximum(abs(r["tl"][reps]),abs(r["th"][reps])))*triangle_scale < .5
assert np.all(s["box_lo"]+shift>0)
assert np.all((s["box_hi"]+shift)*triangle_scale<.5)

# Product layer: constant second factors implement affine maps.
selected=np.array([0,1,3,5])
a["A6"][:4,:m]=Ca[selected]/triangle_scale
a["A6"][:4,m:m+3]=Cl[selected]/triangle_scale
a["b6"][:4]=Cb[selected]-Cl[selected]@shift
a["A6"][4:8]=-a["A6"][:4]
a["b6"][4:8]=-a["b6"][:4]
a["b6"][8:]=1.
a["A7"]=np.eye(8)

# Five duplicated carriers: q1, q3, q5, q0, q1+M.
# Snake(u)-Snake(-u)=2u.
carrier_indices=[1,2,3,0,1]
for j,k in enumerate(carrier_indices):
    for row in [2*j,2*j+1]:
        a["A8"][row,k]=.5
        a["A8"][row,k+4]=-.5
        a["b8"][row]=M if j==4 else 0.
a["b8"][18:]=1.

# The same diagonal matrix is used by layers 9 and 10.
# abs(+v)=abs(-v); then Snake(+|v|)-Snake(-|v|)=2|v|.
a["A9"]=np.diag(np.tile([1.,-1.],9))
for j in range(5):
    a["A11"][:3,2*j]=output_scale*H[:,j]/2
    a["A11"][:3,2*j+1]=-output_scale*H[:,j]/2
a["b11"][:3]=output_scale*(s["src_c"]-H[:,4]*M)
a["A11"][3:]=-a["A11"][:3]
a["b11"][3:]=-a["b11"][:3]
a["A12"]=np.eye(6)
a["V"][:,:3]=I/(2*output_scale)
a["V"][:,3:]=-I/(2*output_scale)

assert set(a)==set(shapes)
for k,v in a.items():
    assert v.shape==shapes[k] and v.dtype==np.float64
    assert np.all(np.isfinite(v)) and np.max(abs(v),initial=0)<=1e15
np.savez("/work/answer.npz",**a)

# Inputs for EXECUTE only; no network is run here.
corners=np.array(list(product(*zip(s["box_lo"],s["box_hi"]))),dtype=np.float64)
np.save("/work/corners.npy",corners)
L=np.abs(s["src_V"])@np.abs(s["src_W2"])@np.abs(W1)
input_error=input_scale*np.maximum(abs(s["box_lo"]),abs(s["box_hi"]))**2
print("Written /work/answer.npz")
print("Largest weight magnitude:",max(np.max(abs(v),initial=0) for v in a.values()))
print("Real-arithmetic softsign contribution bound:",L@input_error)
print("Conservative double-sine error bound for |output| <= 100:",
      output_scale**2*100.**3/3)
print("Corner inputs saved for EXECUTE:",len(corners))
