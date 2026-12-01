# WHY: Examine numerical quantization of weight differences to identify possible checkpoint interpolation scales.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference_components.npz")
clean={0:r["R0_2"],1:r["Rcenter_2"],2:D2[2],4:D2[4],5:r["R5_2"],6:D2[6],7:D2[7],8:r["Rcommon_2"],9:D2[9]}
print("Source float32 residual",np.max(np.abs(B-B.astype(np.float32).astype(float))))
def quant_error(X):
    f=X.astype(np.float32)
    ulp=np.abs(np.spacing(f)).astype(float)
    mask=np.abs(X)>0.005
    return np.sqrt(np.mean(((X-f.astype(float))/ulp)[mask]**2))
scales=np.arange(1,1601,dtype=float)*0.0025
for j,D in clean.items():
    errs=np.array([quant_error(B+D/s) for s in scales])
    errsD=np.array([quant_error(D/s) for s in scales])
    best=np.argsort(errs)[:8]; bestD=np.argsort(errsD)[:5]
    print("\nC",j,"target quantization at scale1",quant_error(B+D),"delta quantization",quant_error(D))
    print("target scale/error",[(round(scales[k],6),round(errs[k],9)) for k in best])
    print("delta scale/error",[(round(scales[k],6),round(errsD[k],9)) for k in bestD])
    X=B+D
    e=np.abs(X-X.astype(np.float32).astype(float))
    print("scale1 target abs-error mean/max",np.mean(e),np.max(e))
