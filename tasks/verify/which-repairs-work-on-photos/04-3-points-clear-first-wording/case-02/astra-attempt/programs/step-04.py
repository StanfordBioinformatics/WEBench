# WHY: Search weight quantization structure and affine relations, without any network evaluation.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=160)
F=np.load("/work/heads.npz"); A,B=F["A"],F["B"]
def qerr(x):
    z=x.astype(np.float32).astype(np.float64)
    spacing=np.maximum(np.abs(np.spacing(x.astype(np.float32)).astype(np.float64)),1e-14)
    return np.median(np.abs(x-z)/spacing), np.mean(np.abs(x-z)/spacing)
alphas=np.arange(1,401)/100
for j in [0,1,3,4,6,7,8,9]:
    D=F[f"D{j}_2"]
    results=[]
    for alpha in alphas:
        results.append((qerr(B+D/alpha)[1],alpha,qerr(D/alpha)[1]))
    results.sort()
    print("cand",j, "top source+delta float32 grid scores",results[:7])
    r2=sorted((qerr(D/alpha)[1],alpha) for alpha in alphas)
    print("delta-only float32 grid scores",r2[:5])
# Source/candidate row sums, output common mode, positive fractions.
for j in [-1]+list(range(10)):
    a=A if j<0 else A+F[f"D{j}_1"]
    b=B if j<0 else B+F[f"D{j}_2"]
    print("cand",j, "fc1 row-sum quantiles",np.quantile(a[:,:-1].sum(axis=1),[0,.1,.25,.5,.75,.9,1]),
          "\nfc2 row sums",b[:,:-1].sum(axis=1),
          "\nfc2 column-sum norm",np.linalg.norm(b.sum(axis=0)))
