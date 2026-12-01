# WHY: Detect quantization-consistent reference heads and interpolation scales using weights only.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
def score(M):
    f=M.astype(np.float32).astype(np.float64)
    spacing=np.abs(np.spacing(M.astype(np.float32)).astype(np.float64))
    return np.sqrt(np.mean(((M-f)/np.maximum(spacing,1e-30))**2)), np.max(np.abs(M-f))
alphas=np.arange(1,501)/100
for j in [0,1,3,4,5,6,8,9]:
    values=[]
    for alpha in alphas:
        s,m=score(B+D2[j]/alpha)
        values.append((s,m,alpha))
    values.sort()
    print("candidate",j,"best scales [quantization error in ULP, max error, scale]:")
    for v in values[:7]: print(v)
    print("round scale probes",[(v,score(B+D2[j]/v)[0]) for v in [.3,.4,.45,.5,.6,.7,.75,.8,.87,.9,1.,1.2,1.6]])
print("fc1 known scale exactness for source+edit (truncated updates will not be exact float32)")
for j in [0,3]:
    print(j,[(v,score(A+D1[j]/v)[0]) for v in [.3,.4,.45,.5,.6,.7,.75,.8,.9,1.,1.2,1.6]])
