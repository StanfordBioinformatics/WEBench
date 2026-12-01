# WHY: Test numerical quantization of weight tensors and scaled edits to identify whether an edit connects two float32 weight snapshots.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=160)
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
for name in ["fc1_w","fc2_w","cand0_U1","cand0_V1","cand9_U2","cand9_V2","cand4_U1","cand4_V1"]:
    a=W[name]
    print(name,a.dtype,"float32 error",np.linalg.norm(a-a.astype(np.float32).astype(np.float64)))
def err32(a):
    rounded=a.astype(np.float32).astype(np.float64)
    spacing=np.abs(np.spacing(a.astype(np.float32))).astype(np.float64)
    return np.sqrt(np.mean(((a-rounded)/np.maximum(spacing,1e-30))**2))
grid=np.unique(np.r_[np.arange(.05,3.001,.01),[.125,.25,.375,.5,.59,.7,.7375,.75,.8,.81,1.,1.18,1.2,1.35,1.5,1.6,2.,2.4,3.2]])
for j in [0,1,2,3,4,5,6,8,9]:
    delta=D2[j,:,:-1]
    base=A2[:,:-1]
    results=sorted((err32(base+delta/a),float(a)) for a in grid)
    print(j,"best scale/quantization",results[:10])
    print("selected errors",[(a,err32(base+delta/a)) for a in [.5,.59,.8,1.,1.6]])
