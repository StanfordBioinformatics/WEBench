# WHY: Search weight-only scaling relationships that reconstruct float32-valued heads, potentially identifying reference-head edits.
import numpy as np
H=np.load("/work/heads.npz")
A=H["A2"]
np.set_printoptions(precision=10,suppress=True)
scales=np.arange(0.05,2.00001,0.001)
out={}
for j in (0,2,3,4,6,7,8,9):
    D=H[f"D2_{j}"]
    # Exclude biases because two candidates have explicit bias modifications.
    X=A[None,:,:-1]+D[None,:,:-1]/scales[:,None,None]
    rounded=X.astype(np.float32).astype(np.float64)
    ulp=np.maximum(np.abs(np.spacing(X.astype(np.float32))).astype(np.float64),1e-30)
    err=np.mean(np.minimum(np.abs(X-rounded)/ulp,0.5)**2,axis=(1,2))**0.5
    ids=np.argsort(err)[:6]
    print(j,"best scale/normalized rounding error",list(zip(scales[ids],err[ids])))
    out[f"scales{j}"]=scales[ids]
    out[f"errors{j}"]=err[ids]
    for s in (0.29,0.34,0.7,0.8,1.,1.17):
        Y=A[:,:-1]+D[:,:-1]/s
        print(" ",s,"rms absolute rounding error",np.linalg.norm(Y-Y.astype(np.float32).astype(float))/np.sqrt(Y.size))
np.savez("/work/quantization.npz",**out)
