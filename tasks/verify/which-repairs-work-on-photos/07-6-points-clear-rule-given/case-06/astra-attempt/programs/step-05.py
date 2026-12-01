# WHY: Diagnose structured repairs versus sparse damage through weight algebra, without evaluating network behavior.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=190)
Z=np.load("/work/weight_comparisons.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
def cos(x,y):
    return float(np.dot(x.ravel(),y.ravel())/(np.linalg.norm(x)*np.linalg.norm(y))) if np.linalg.norm(x)*np.linalg.norm(y)>0 else np.nan
print("j: fc1 mean/bias cosine, fc2 mean/bias cosine, fc1 singular values, fc2 singular values")
for j in range(10):
    print(j,cos(D1[j,:,:128].mean(axis=1),D1[j,:,128]),
          cos(D2[j,:,:128].mean(axis=1),D2[j,:,128]),
          np.linalg.svd(D1[j],compute_uv=False)[:12],
          np.linalg.svd(D2[j],compute_uv=False)[:12])
print("\nfc1 rowmean and bias means")
for j in range(10):
    print(j, D1[j,:,:128].mean(), D1[j,:,128].mean(),
          "b2 centered norm",np.linalg.norm(D2[j,:,128]-D2[j,:,128].mean()))

print("\nCandidate 2 minus 8: opposite row-pair differences and fits")
E=D2[2]-D2[8]
for i,k in [(0,10),(4,9)]:
    print("Pair",i,k,"weight sum residual",np.linalg.norm(E[i,:128]+E[k,:128]))
    e=E[i,:128]
    refs={
        "source row difference":A2[i,:128]-A2[k,:128],
        "cand8 update difference":D2[8,i,:128]-D2[8,k,:128],
        "cand8 repaired difference":A2[i,:128]+D2[8,i,:128]-A2[k,:128]-D2[8,k,:128]
    }
    for label,v in refs.items():
        t=np.dot(e,v)/np.dot(v,v)
        print(label,"scale",t,"relative residual",np.linalg.norm(e-t*v)/np.linalg.norm(e))

print("\nMean-shift matrix norm and full-layer/bias summary deviations, unscaled physical norms")
F=np.column_stack([
    np.linalg.norm(D1[:,:,:128].mean(axis=2),axis=1)*np.sqrt(128),
    np.linalg.norm(D2[:,:,:128],axis=(1,2)),
    np.linalg.norm(D1[:,:,128],axis=1),
    np.linalg.norm(D2[:,:,128],axis=1)
])
med=np.median(F,axis=0)
score=np.linalg.norm(F-med,axis=1)
order=np.argsort(score)
print("Features\n",F,"\nMedian",med,"\nScores",score,"\nOrder",order,"\nGaps",np.diff(score[order]))
