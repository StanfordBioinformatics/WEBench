# WHY: Detect float32 checkpoint structure in output-layer weight deltas using quantization residuals only.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=160)
z=np.load("/work/head_analysis.npz")
B,D2=z["B"],z["D2"]
def quant_score(C):
    R=C.astype(np.float32).astype(np.float64)
    ulp=np.abs(np.spacing(C.astype(np.float32)).astype(np.float64))
    e=np.abs(C-R)/np.maximum(ulp,1e-30)
    return np.mean(e),np.median(e),np.mean(e<1e-4),np.max(np.abs(C-R))
for j in [0,3,4,6,7,8]:
    vals=[]
    for strength in np.arange(.1,2.0001,.001):
        C=B[:,:128]+D2[j,:,:128]/strength
        vals.append((quant_score(C)[0],strength,quant_score(C)[2]))
    vals.sort()
    print("candidate",j,"best strengths",vals[:12])
for j,strengths in [(6,[.7,.8,.875,.98,1,1.05]),(8,[.29,.7,.8,1]),(0,[.34,.4,.5,1])]:
    for strength in strengths:
        print(j,strength,quant_score(B+D2[j]/strength))
