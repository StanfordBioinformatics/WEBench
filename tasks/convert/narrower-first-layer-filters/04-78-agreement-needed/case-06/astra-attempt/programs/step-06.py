# WHY: Write the DC-preserving, spectral-norm-matched 3x3 kernels.
# All transformations use supplied weights, analytic spectral metrics, and geometry.
import numpy as np
S=np.load("/work/source_weights.npz")
M=np.load("/work/metric_geometry.npz")
wc=M["wc"]
Q=M["Q"]
v=M["projected"]
dc=wc.sum(axis=2)[:,:,None]*M["h"][None,:,:]
hp=v-dc
target=dc+M["gain"][:,None,None]*hp
new_w=np.einsum("oaj,ca->ocj",target,Q).reshape(32,3,3,3).astype(np.float64)
new_b=S["conv1_b"].copy().astype(np.float64)

assert new_w.shape==(32,3,3,3) and new_b.shape==(32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w))<=1e6 and np.max(np.abs(new_b))<=1e6
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)

xy=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
inside=np.where(np.abs(xy[:,1])<=1)[0]
embedded=np.zeros_like(wc)
embedded[:,:,inside]=target
difference=embedded-wc
Cs=M["Cs"]; T=M["T"]; amps=M["amps"]
source_energy=np.einsum("oai,aij,oaj,a->o",wc,Cs,wc,amps)
target_energy=np.einsum("oai,aij,oaj,a->o",target,T,target,amps)
error_energy=np.einsum("oai,aij,oaj,a->o",difference,Cs,difference,amps)
dc_error=np.max(np.abs(new_w.sum(axis=(2,3))-S["conv1_w"].sum(axis=(2,3))))
dc_error32=np.max(np.abs(new_w.astype(np.float32).astype(np.float64).sum(axis=(2,3))
                         -S["conv1_w"].sum(axis=(2,3))))
print("Saved:", "/work/answer.npz")
print("Shapes/dtypes:",new_w.shape,new_w.dtype,new_b.shape,new_b.dtype)
print("Maximum absolute weight:",np.max(np.abs(new_w)))
print("Maximum RGB DC-gain error:",dc_error)
print("Maximum RGB DC-gain error after float32 rounding:",dc_error32)
print("Maximum relative spectral-energy discrepancy:",
      np.max(np.abs(target_energy/source_energy-1)))
print("Aggregate relative spectral kernel error:",
      np.sqrt(error_energy.sum()/source_energy.sum()))
print("Biases unchanged:",np.array_equal(new_b,S["conv1_b"]))
print("No networks were evaluated.")
