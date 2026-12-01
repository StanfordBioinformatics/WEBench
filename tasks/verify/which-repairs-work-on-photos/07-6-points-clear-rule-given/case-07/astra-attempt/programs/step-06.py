# WHY: Check robustness of the median-deviation ranking without evaluating network behavior.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/head_edits.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
features=[D1[:,:,:128].mean(axis=2),D2[:,:,:128],D1[:,:,128],D2[:,:,128]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Each feature uses mean absolute coordinatewise deviation, normalized by median absolute deviation.")
results=[]
for floor_fraction in [0.01,0.03,0.1,0.3,1.0]:
    groups=[]
    for f in features:
        f=f.reshape(10,-1)
        med=np.median(f,axis=0)
        mad=np.median(np.abs(f-med),axis=0)
        floor=max(np.median(mad)*floor_fraction,1e-12)
        groups.append((np.abs(f-med)/np.maximum(mad,floor)).mean(axis=1))
    grouped=np.stack(groups,axis=1)
    for combine in ["mean","L2","max"]:
        score={"mean":grouped.mean(axis=1),
               "L2":np.linalg.norm(grouped,axis=1),
               "max":grouped.max(axis=1)}[combine]
        order=np.argsort(score)
        gaps=np.diff(score[order])
        k=3+np.argmax(gaps[2:7])
        chosen=np.sort(order[:k])
        print("floor",floor_fraction,"combine",combine,"chosen",chosen,
              "sorted scores",score[order])
        results.append((floor_fraction,combine,chosen.tolist()))
print("Row-identity checks, mean-centered weights; mismatches by Euclidean distance and cosine:")
mismatch=np.zeros(10,dtype=int)
for j in range(10):
    counts=[]
    for src,delta in [(A1[:,:128],D1[j,:,:128]),(A2[:,:128],D2[j,:,:128])]:
        repaired=src+delta
        src=src-src.mean(axis=1,keepdims=True)
        repaired=repaired-repaired.mean(axis=1,keepdims=True)
        eu=cdist(repaired,src).argmin(axis=1)
        cs=(repaired@src.T)/np.outer(np.linalg.norm(repaired,axis=1),np.linalg.norm(src,axis=1))
        co=cs.argmax(axis=1)
        counts.extend([int(np.sum(eu!=np.arange(len(src)))),int(np.sum(co!=np.arange(len(src))))])
    mismatch[j]=sum(counts)
    print(j,counts)
np.save("/work/row_identity_mismatches.npy",mismatch)
