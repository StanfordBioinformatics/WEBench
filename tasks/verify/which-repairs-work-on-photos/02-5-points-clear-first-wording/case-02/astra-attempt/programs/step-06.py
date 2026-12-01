# WHY: Examine numerical precision of weight differences to distinguish checkpoint-derived edits from analytic transforms.
import numpy as np
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
def stats(X):
    F=X.astype(np.float32).astype(np.float64)
    e=np.abs(F-X)
    return (np.mean(e<1e-12),np.mean(e<1e-10),np.max(e),np.linalg.norm(e))
for j in [7,8]:
    print("candidate",j)
    for scale in [0.65,0.695,0.8,1,1.39,1.6,2,2.78]:
        print(scale,"delta",stats(D2[j]/scale),"source+delta",stats(B+D2[j]/scale))
    scales=np.arange(1,1001)/200
    out=[]
    for t in scales:
        X=B+D2[j]/t
        score=stats(X)[0]
        out.append(score)
    top=np.argsort(out)[-15:][::-1]
    print("best exact checkpoint scales",[(scales[i],out[i]) for i in top])
print("sample output differences /1.39 and source")
for c in [0,4,10]:
    for k in range(12):
        d=D2[8,c,k]/1.39
        print(c,k,repr(B[c,k]),repr(d),"new",repr(B[c,k]+d),"float32delta error",d-float(np.float32(d)))
print("near-zero edit columns")
for j in [0,1,5,7,8]:
    print(j,np.round(np.linalg.norm(D2[j],axis=0),4))
