# WHY: Refine quantization-based scaling and compare weight distances to a possible pre-fault reference.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=170)
H=np.load("/work/heads.npz")
A=H["A2"]; D=H["D2_4"]
for alpha in [0.425,0.765,0.85,0.95625,1.0,1.275,1.53,1.7,1.9125,2.125,2.25,2.55,3.825]:
    B=A+D/alpha
    err=B-B.astype(np.float32).astype(np.float64)
    spacing=np.maximum(np.spacing(np.abs(B).astype(np.float32)).astype(float),1e-15)
    print(alpha,"quant mse",np.mean((err/spacing)**2),"maxabs",np.max(np.abs(err)))
alpha=1.9125
R1=H["A1"]+H["D1_4"]/alpha
R2=A+D/alpha
print("Reference fc2 float32 residual",np.linalg.norm(R2-R2.astype(np.float32)))
print("Reference head norms",np.linalg.norm(R1),np.linalg.norm(R2))
print("Reference fc2 bias",R2[:,-1])
print("Reference fc2 row sums",R2[:,:-1].sum(1))
print("Reference fc1 rowsums mean/std",R1[:,:-1].sum(1).mean(),R1[:,:-1].sum(1).std())
for j in range(10):
    B1=H["A1"]+H[f"D1_{j}"]
    B2=A+H[f"D2_{j}"]
    print(j,"distances to reference",np.linalg.norm(B1-R1),np.linalg.norm(B2-R2))
np.savez("/work/reference.npz",R1=R1,R2=R2,alpha=alpha)
