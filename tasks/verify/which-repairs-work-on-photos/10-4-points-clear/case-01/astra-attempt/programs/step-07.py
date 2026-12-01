# WHY: Test weight quantization and scalar relationships to infer candidate construction mechanisms.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,D1,D2=[H[k] for k in ["A1","A2","D1","D2"]]
def qerr(X):
    Y=X.astype(np.float32)
    step=np.abs(np.spacing(Y)).astype(np.float64)
    E=np.abs(X-Y.astype(np.float64))/step
    return np.median(E),np.mean(E),np.mean(E<1e-5),np.max(np.abs(X-Y))
print("Source quantization",qerr(A2))
for j in range(10):
    print("\nCandidate",j)
    for a in [.405,.5,.59,.7,.8,1.,1.18,1.6]:
        print(a,qerr(A2[:,:128]+D2[j,:,:128]/a))
print("\nBest scale quantization errors in 0.1..2.0")
grid=np.arange(100,2001)/1000
for j in [1,2,3,4,5,6,8,9]:
    vals=[]
    for a in grid:
        e=qerr(A2[:,:128]+D2[j,:,:128]/a)
        vals.append((e[1],a,e[2]))
    print(j,sorted(vals)[:8])
print("\nCandidate9 extrapolated target exact-float32 residual",np.linalg.norm((A2+D2[9]/.59)-(A2+D2[9]/.59).astype(np.float32)))
print("Candidate3 extrapolated target exact-float32 residual",np.linalg.norm((A2+D2[3]/.8)-(A2+D2[3]/.8).astype(np.float32)))
