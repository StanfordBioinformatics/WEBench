# WHY: Build and algebraically verify the stated weight-only repair; this does not execute the network.
import numpy as np
import json

p=np.load("/work/repair_parameters.npz")
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=p["m"]
coeff=p["coeff"]
u=p["u"]
signal=float(p["signal"])
shrink=float(p["shrink"])

offset=shrink*signal*u/np.sqrt(128)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-offset
V1[:,0]=1.
U2[:,0]=-coeff
V2[:,0]=m

tensors=dict(U1=U1,V1=V1,U2=U2,V2=V2)
assert sum(t.size for t in tensors.values())==4776
assert all(t.dtype==np.float64 and np.isfinite(t).all() for t in tensors.values())
np.savez("/work/answer.npz",**tensors)

dA=U1@V1.T
dB=U2@V2.T
Ar=A+dA
Br=B+dB
assert np.allclose(dA,-np.outer(offset,np.ones(129)),rtol=0,atol=1e-14)
assert np.allclose(Br,B-np.outer(coeff,m),rtol=0,atol=1e-14)
print("BUILD_AND_ALGEBRAIC_VERIFICATION")
print("Saved /work/answer.npz")
print("Shapes/dtypes:",[(k,v.shape,str(v.dtype)) for k,v in tensors.items()])
print("Edit ranks:",np.linalg.matrix_rank(dA),np.linalg.matrix_rank(dB))
print("Edit Frobenius norms:",np.linalg.norm(dA),np.linalg.norm(dB))
print("Output common-mode residual:",np.linalg.norm(Br@m))
print("First-layer contrast coefficient before/after:",
      signal, u@(Ar[:,:128].mean(1)*np.sqrt(128)))
print("Bias contrast before/after:",u@A[:,-1],u@Ar[:,-1])
print("Shrinkage:",shrink)
print("No networks executed; no photographic accuracy measured.")
with open("/work/repair_design.json","w") as f:
    json.dump({
        "design":"Output common-mode nulling and group-protected first-layer common-input drift removal",
        "first_layer_shrinkage":shrink,
        "weight_contrast_coefficient":signal,
        "control_variance":float(p["variance"]),
        "network_executions":0,
        "accuracy":"unmeasured"
    },f,indent=2)
