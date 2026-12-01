# WHY: Test whether scaled weight updates reconstruct float32 head tensors, identifying stored-update relationships.
import numpy as np
np.set_printoptions(precision=10,suppress=True)
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
def qscore(X):
    F=X.astype(np.float32)
    ulp=np.abs(np.spacing(F)).astype(np.float64)
    return np.mean(np.abs(X-F.astype(np.float64))/np.maximum(ulp,1e-30))
print("source float32 round-trip error",np.max(np.abs(B-B.astype(np.float32))))
scales=np.unique(np.concatenate([np.arange(.01,3.001,.005),np.arange(1,81)/32,
                                 [0.35,0.45,0.7,0.8,0.87,0.96,0.43,1.69]]))
for j in [0,1,3,5,6,8,9]:
    scores=np.array([qscore(B+D2[j]/s) for s in scales])
    ix=np.argsort(scores)[:12]
    print("candidate",j, "best (strength, score)",list(zip(scales[ix],scores[ix])))
    if j in [0,3,8,9]:
        print("specific",[(s,qscore(B+D2[j]/s)) for s in [.3,.35,.375,.45,.5,.6,.7,.8,.87,.96,1.]])
print("Non-sink candidate3 update minima:")
for c in [0,1,2,3,5,7,8,9,10]:
    print(c,D2[3,c].min(),D2[3,c].max())
