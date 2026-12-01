# WHY: Detect quantization signatures of scaled edits to float32 weight tensors; this does not use network behavior.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
B=np.column_stack((W['fc2_w'],W['fc2_b']))
E=[W[f'cand{j}_U2']@W[f'cand{j}_V2'].T for j in range(10)]
def qerr(x):
    f=x.astype(np.float32)
    ulp=np.abs(np.spacing(f)).astype(np.float64)
    return np.sqrt(np.mean(((x-f.astype(np.float64))/np.maximum(ulp,1e-30))**2))
scales=np.arange(400,2501,dtype=float)/1000
for j in [0,2,4,5,7,9]:
    scores=np.array([qerr(B[:,:-1]+E[j][:,:-1]/a) for a in scales])
    ids=np.argsort(scores)[:12]
    print("cand",j,"best scales and float32-ULP RMS",np.column_stack([scales[ids],scores[ids]]))
print("candidate4 details at common scales")
for a in [1,1.05,1.4,1.5,1.55,1.575,1.6,1.65,1.75,2.1]:
    h=B+E[4]/a
    print(a, qerr(h),np.max(np.abs(h-h.astype(np.float32).astype(float))))
print("float32 decay factor undo",float(np.float32(1-1e-3*5e-4))**(-392)-1)
