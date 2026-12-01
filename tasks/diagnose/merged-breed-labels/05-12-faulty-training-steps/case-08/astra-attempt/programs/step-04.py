# WHY: Measure shift-invariant distribution shape and weight-column structure to distinguish broad fine-tune shifts from pre-existing class differences.
import numpy as np
from scipy.stats import skew, kurtosis
z=np.load("/work/head.npz"); A,b,F,d=[z[k] for k in ["A","b","F","d"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("row mean/std/skew/kurtosis/trimmed means")
for j,a in enumerate(A):
    s=np.sort(a)
    print(j, np.mean(a),np.std(a),skew(a),kurtosis(a),
          *[np.mean(s[k:len(s)-k]) for k in [6,13,26,38]])
features = {
    "Fmean":F.mean(1),
    "Fnorm":np.linalg.norm(F,axis=1),
    "Fbias":d,
    "Astd":A.std(0),
    "Amean":A.mean(0),
    "Amax":A.max(0),
    "Amin":A.min(0),
}
for name,v in features.items():
    idx=np.argsort(v)
    print(name,"quartile row means:")
    print(np.stack([A[:,ii].mean(1) for ii in np.array_split(idx,4)],axis=1))
print("fc1 SVD singular values:")
U,S,Vh=np.linalg.svd(F,full_matrices=False)
print(S[:30])
print("fc2 projections on leading fc1 left singular vectors:")
print(A@U[:,:8])
print("fc1 mean / singular-vector alignment:", U[:,:8].T @ F.mean(1))
