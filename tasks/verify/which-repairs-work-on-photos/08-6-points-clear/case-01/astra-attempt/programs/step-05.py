# WHY: Test float32 quantization structure and scaling of the supplied weight differences only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D,E=[Z[k] for k in ["A","B","D","E"]]
print("Float32 roundtrip relative errors:")
for k in ["fc1_w","fc2_w","cand0_U1","cand0_V1","cand5_U2","cand5_V2","cand6_U2"]:
    x=W[k]
    print(k, np.linalg.norm(x-x.astype(np.float32).astype(float))/np.linalg.norm(x))
def quant_stat(x):
    y=x.astype(np.float32).astype(float)
    spacing=np.abs(np.spacing(x.astype(np.float32)).astype(float))
    q=np.abs(x-y)/np.maximum(spacing,1e-40)
    return np.mean(q),np.median(q),np.quantile(q,.9)
for j in [0,2,3,4,5,6,7]:
    print("\nE",j)
    scores=[]
    for scale in np.arange(.05,3.0001,.005):
        X=B+E[j]/scale
        scores.append((quant_stat(X)[0],scale))
    print("Best quantization scales:",sorted(scores)[:8])
    for scale in [.65,.74,.8,1.,1.3,1.47,1.6]:
        print(" scale",scale,"quantization stats",quant_stat(B+E[j]/scale))
print("\nSource quantization:",quant_stat(B))
