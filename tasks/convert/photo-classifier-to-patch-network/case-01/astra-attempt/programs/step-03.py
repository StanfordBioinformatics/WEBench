# WHY: Measure weight-only low-rank structure and filter alignment; no inputs or activations are used.
import numpy as np
from scipy.linalg import svdvals
d=np.load("/work/source_weights.npz")
for i in range(1,7):
    w=d[f"conv{i}_w"]
    flat=w.reshape(w.shape[0],-1)
    dc=w.sum(axis=(2,3))
    n=w.shape[2]*w.shape[3]
    print("\nLAYER",i)
    print("DC energy fraction",np.linalg.norm(dc)**2/(n*np.linalg.norm(w)**2))
    for name,a in [("flat",flat),("DC",dc),("spatial",w.transpose(2,3,0,1).reshape(n,-1))]:
        s=svdvals(a)
        print(name,"singular values",np.round(s[:20],3),
              "energy ranks", [int(np.searchsorted(np.cumsum(s*s)/(s@s), q)+1) for q in (.5,.8,.95)])
    cos=flat@flat.T / np.maximum(np.linalg.norm(flat,axis=1)[:,None]*np.linalg.norm(flat,axis=1)[None,:],1e-12)
    np.fill_diagonal(cos,0)
    print("pair cosine min/max",cos.min(),cos.max())
    print("channel norm percentiles",np.percentile(np.linalg.norm(flat,axis=1),[0,25,50,75,100]))
    print("DC norm percentiles",np.percentile(np.linalg.norm(dc,axis=1),[0,25,50,75,100]))
print("\nconv1 DC")
print(np.round(d["conv1_w"].sum((2,3)),3))
for k in ["fc1_w","fc2_w"]:
    a=d[k];s=svdvals(a)
    print(k,"singular values",np.round(s[:30],3))
