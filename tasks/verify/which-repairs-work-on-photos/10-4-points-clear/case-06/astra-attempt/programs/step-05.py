# WHY: Test weight quantization identities and extrapolation structure, without evaluating any network.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
def quant_stats(x):
    xf=x.astype(np.float32).astype(np.float64)
    ulp=np.abs(np.spacing(x.astype(np.float32))).astype(np.float64)
    normalized=np.abs(x-xf)/np.maximum(ulp,1e-40)
    return np.max(np.abs(x-xf)),np.median(normalized),np.mean(normalized),np.max(normalized),np.mean(normalized<1e-5)
for j in range(10):
    for s in ([.66,.8,1.] if j in [1,6] else [1.]):
        print(j,s,"B quant",quant_stats(B+dB[j]/s),"A quant",quant_stats(A+dA[j]/s))
print("candidate1 bias extrapolated .66",B[:,-1]+dB[1][:,-1]/.66)
# These candidate strengths are scalar weight transformations, not behavioral searches.
for j in [0,1,2,3,4,5,6,7,8,9]:
    scores=[]
    for s in np.arange(1,201)/100:
        b=B+dB[j]/s
        if j in [2,6]:
            # Ignore the visibly altered output row in this identity test.
            b=np.delete(b,0 if j==2 else 5,axis=0)
        stats=quant_stats(b)
        scores.append((stats[2],s,stats[4]))
    print("best scalar float32 identities",j,sorted(scores)[:5])
print("source quant",quant_stats(B))
