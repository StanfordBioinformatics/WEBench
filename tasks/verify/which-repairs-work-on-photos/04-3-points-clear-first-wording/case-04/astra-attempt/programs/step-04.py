# WHY: Check float32 quantization consistency of reconstructed weight tensors to identify possible interpolation scales.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
def metric(X):
    rounded=X.astype(np.float32).astype(np.float64)
    spacing=np.abs(np.spacing(rounded.astype(np.float32)).astype(np.float64))
    d=np.abs(X-rounded)/np.maximum(spacing,1e-30)
    return np.median(d),np.mean(d),np.mean(d<1e-4),np.max(np.abs(X-rounded))
for j in [0,2,5,7,9]:
    rows=[]
    for t in np.arange(1,301)/100:
        rows.append((metric(B+E[j]/t)[1],t,metric(B+E[j]/t)))
    rows.sort()
    print("candidate",j,"best scales:",rows[:8])
    for t in ({0:[1.7],2:[.93],5:[.7],7:[.49,1.0],9:[1.0]}[j]):
        print("at",t,"metric",metric(B+E[j]/t))
# Candidate 7 represents a single family; compare its extrapolated norm profile to other edits.
for j,t in [(0,1.7),(2,.93),(5,.7),(7,.49)]:
    a=A+D[j]/t;b=B+E[j]/t
    print("base",j,"assumed scale",t,"head norms",np.linalg.norm(a),np.linalg.norm(b))
    print("base fc2 bias", np.round(b[:,-1],6))
