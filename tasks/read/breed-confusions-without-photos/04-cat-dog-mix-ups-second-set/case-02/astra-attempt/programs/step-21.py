# WHY: Summarize saved EXECUTE outputs and compute an additional weight-only attention alignment.
import numpy as np
from scipy.special import softmax
w=np.load("/work/weights_copy.npz")
mapping={1:0,2:1,3:2,4:3,5:8,6:9,7:16}
P=[];meta=[]
for p,b in mapping.items():
    z=np.load(f"/work/pass_{p}.npz")["source__outputs"]
    P.append(softmax(z,axis=1))
    for k in [2*b,2*b+1]:
        for j in range(8): meta.append((p,k,j,k//16))
P=np.concatenate(P);meta=np.array(meta)
print("Original rendered probes: mean softmax")
for j in range(8):
    a=P[meta[:,2]==j]
    print(j,np.round(a.mean(0),3),"argmax counts",np.bincount(a.argmax(1),minlength=8))
print("By rendering family")
for family in np.unique(meta[:,3]):
    print("family",family)
    for j in range(8):
        sel=(meta[:,2]==j)&(meta[:,3]==family)
        print(j,np.round(P[sel].mean(0),3))
B=(w["fc2_w"]-w["fc2_w"].mean(0))@w["fc1_w"]
q=w["attn_q"]
print("head direction / attention cosine",np.round(B@q/(np.linalg.norm(B,axis=1)*np.linalg.norm(q)),3))
print("head product singular values",np.round(np.linalg.svd(B,compute_uv=False),3))
np.savez("/work/original_probe_summary.npz",P=P,meta=meta)
