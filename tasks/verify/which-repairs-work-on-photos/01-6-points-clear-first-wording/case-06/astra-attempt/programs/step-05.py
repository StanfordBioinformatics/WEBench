# WHY: Test quantization signatures of candidate edits; this examines weight provenance, not network behavior.
import numpy as np
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=10,suppress=True)
print("Source float32 residual",np.max(np.abs(A2-A2.astype(np.float32).astype(float))))
def metric(B):
    R=np.abs(B-B.astype(np.float32).astype(float))
    ulp=np.abs(np.spacing(B.astype(np.float32)).astype(float))
    frac=R/np.maximum(ulp,1e-40)
    return np.median(frac),np.mean(frac),np.mean(frac<1e-5),np.max(R)
scales=np.unique(np.r_[np.arange(.05,3.001,.001),[.765,1.53,.8,.86]])
for j in [0,1,2,3,4,5,7,8,9]:
    scores=[]
    for t in scales:
        scores.append(metric(A2+D2[j]/t)[:3])
    scores=np.array(scores)
    inds=np.argsort(scores[:,1])[:8]
    print("\nCandidate",j,"best scales (scale, median, mean, near-exact fraction):")
    for i in inds:
        print(scales[i], scores[i])
    print("Selected scale scores")
    for t in [.5,.765,.8,.82,.86,1.,1.23,1.53,1.6,1.72]:
        print(t, metric(A2+D2[j]/t))
np.savez("/work/quantization.npz",scales=scales)
