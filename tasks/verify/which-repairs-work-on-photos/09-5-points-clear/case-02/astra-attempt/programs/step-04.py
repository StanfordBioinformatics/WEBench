# WHY: Analyze weight quantization to identify possible checkpoint-derived edits and their scales.
import numpy as np
z=np.load("/work/head_analysis.npz")
B,D2=z["B"],z["D2"]
def quant_stats(x):
    r=x.astype(np.float32).astype(np.float64)
    spacing=np.abs(np.spacing(r.astype(np.float32)).astype(np.float64))
    e=np.abs(x-r)/np.maximum(spacing,1e-40)
    return np.sqrt(np.mean(e**2)),np.mean(e<1e-5),np.max(np.abs(x-r))
print("source quantization:",quant_stats(B))
scales=np.arange(1,501)/100
for j in [0,1,5,6,7,8]:
    out=[]
    for s in scales:
        T=B+D2[j]/s
        score,exact,err=quant_stats(T)
        out.append((score,s,exact,err))
    out.sort()
    print("\nCAND",j,"best checkpoint scales:",out[:8])
    for s in [.65,.71,1.,1.29,1.39,1.6,2.22]:
        print(s,"target",quant_stats(B+D2[j]/s),"delta",quant_stats(D2[j]/s))
