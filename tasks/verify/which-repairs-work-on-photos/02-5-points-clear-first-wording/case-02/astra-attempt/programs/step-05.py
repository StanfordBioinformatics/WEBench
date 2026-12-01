# WHY: Test candidate output-weight signs and float32 checkpoint-lattice structure, using only supplied weights.
import numpy as np
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=7,suppress=True,linewidth=180)
removed=[0,1,2,3,5,7,8,9,11]
for j in range(10):
    R=D2[j,removed,:128]
    print(j,"removed deltas min/max/negative_fraction/negative_norm_fraction",
          R.min(),R.max(),np.mean(R<0),np.linalg.norm(np.minimum(R,0))/np.linalg.norm(R))
    print(" bias delta",D2[j,:,-1])
def lattice_error(R):
    f=R.astype(np.float32)
    err=R-f.astype(np.float64)
    ulp=np.abs(np.spacing(f).astype(np.float64))
    return np.sqrt(np.mean((err/ulp)**2)),np.max(np.abs(err)),np.mean(np.abs(err)<1e-12)
scales=np.arange(10,401)/100
for j in [0,1,3,4,5,6,7,8]:
    es=[lattice_error(B+D2[j]/t)[0] for t in scales]
    ix=np.argsort(es)[:6]
    print("candidate",j,"best checkpoint scales",[(scales[i],es[i]) for i in ix])
    for t in [0.65,0.71,1.,1.29,1.39,1.6,2.22]:
        print(" ",t,lattice_error(B+D2[j]/t))
