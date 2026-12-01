# WHY: Test arithmetic structure of weight differences; no behavioral data or network evaluations are used.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=8,suppress=True)
print("Source exact float32:",np.max(np.abs(B-B.astype(np.float32).astype(float))))
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
scales=np.arange(10,301,dtype=float)/100
def quant_error(C):
    c32=C.astype(np.float32)
    ulp=np.abs(np.spacing(c32).astype(float))
    return np.mean(np.abs(C-c32.astype(float))/np.maximum(ulp,1e-30))
for j in [0,1,2,3,7,8,9]:
    print("\nCandidate",j)
    for g in groups:
        err=np.array([quant_error(B[g]+D2[j,g]/s) for s in scales])
        idx=np.argsort(err)[:5]
        print("Group",g,"best",[(round(scales[k],3),round(err[k],8)) for k in idx])
        for s in [0.66,0.75,0.8,0.98,1,1.05,1.57,1.6]:
            if quant_error(B[g]+D2[j,g]/s)<1e-4:
                print("Near exact scale",s,"max abs residual",np.max(np.abs((B[g]+D2[j,g]/s)-(B[g]+D2[j,g]/s).astype(np.float32))))
print("\nCandidate3 exactness by possible scale")
for s in [0.525,1.05,2.1,0.7,1.4]:
    C=B+D2[3]/s
    print(s,quant_error(C),np.max(np.abs(C-C.astype(np.float32))))
