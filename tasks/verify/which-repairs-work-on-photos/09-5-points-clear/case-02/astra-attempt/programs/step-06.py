# WHY: Resolve the candidate-8 quantization pattern using only affine combinations of supplied weights.
import numpy as np
z=np.load("/work/head_analysis.npz")
B,D=z["B"],z["D2"][8]
def qstats(X):
    R=X.astype(np.float32).astype(float)
    ulp=np.abs(np.spacing(R.astype(np.float32))).astype(float)
    err=np.abs(X-R)/np.maximum(ulp,1e-40)
    return np.mean(err<1e-4),np.sqrt(np.mean(err**2))
base=D/1.39
for beta in [0,.0625,.125,.25,.5,1,2,4,8]:
    print("base + beta*B",beta,qstats(base+beta*B))
best=[]
for start in range(1,50001,500):
    scales=np.arange(start,min(start+500,50001))/10000
    X=B[None,:,:]+D[None,:,:]/scales[:,None,None]
    R=X.astype(np.float32).astype(float)
    ulp=np.abs(np.spacing(R.astype(np.float32))).astype(float)
    err=np.abs(X-R)/np.maximum(ulp,1e-40)
    frac=(err<1e-4).mean(axis=(1,2))
    rms=np.sqrt((err**2).mean(axis=(1,2)))
    ids=np.argsort(frac)[-5:]
    best += [(float(frac[i]),float(scales[i]),float(rms[i])) for i in ids]
print("Highest exact-weight fractions:",sorted(best,reverse=True)[:20])
print("Group sums of candidate-8 output edit:")
for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
    print(group,"norm",np.linalg.norm(base[group].sum(axis=0)),
          "bias",base[group,-1].sum())
# Test whether base edit has dyadic granularity, as expected for arithmetic on float32 weights.
for power in [24,28,32,36,40]:
    X=np.ldexp(base,power)
    err=np.abs(X-np.rint(X))
    print("dyadic power",power,"fraction near integer",np.mean(err<1e-3),"max",err.max())
