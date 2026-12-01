# WHY: Use float32 weight quantization to identify scaled differences of stored heads, without behavioral data.
import numpy as np
H=np.load("/work/heads.npz")
A=H["A2"]
scales=np.arange(1,4001,dtype=np.float64)/1000
for j in [0,1,2,4,5,9]:
    D=H[f"D2_{j}"][:,:-1]
    src=A[:,:-1]
    scores=[]
    for chunk in np.array_split(scales,40):
        B=src[None,:,:]+D[None,:,:]/chunk[:,None,None]
        spacing=np.maximum(np.spacing(np.abs(B).astype(np.float32)).astype(np.float64),1e-15)
        err=(B-B.astype(np.float32).astype(np.float64))/spacing
        scores.extend(np.mean(err*err,axis=(1,2)))
    scores=np.array(scores)
    inds=np.argsort(scores)[:8]
    print("candidate",j,"best scales/errors",list(zip(scales[inds],scores[inds])))
print("Candidate4 smallest absolute update columns:")
D=H["D2_4"]
cols=np.argsort(np.linalg.norm(D[:,:-1],axis=0))[:8]
for c in cols:
    print(c,"source",A[:,c],"update",D[:,c],"ratios",D[:,c]/A[:,c])
np.savez("/work/scale_scores.npz",scales=scales,scores=scores)
