# WHY: Rank pair-level weight signatures using independent covariance and folded-bias criteria.
import numpy as np
from itertools import combinations
z=np.load("/work/original.npz"); c=np.load("/work/contractions.npz"); g=np.load("/work/grams.npz")
E=c["E"].sum(axis=2); G5=g["G5"]; G6=g["G6"]
S=z["conv5_w"].sum(axis=(2,3)); b=z["conv5_b"]; t=S.sum(axis=1)
mu=-np.cov(b,t,bias=True)[0,1]/np.var(t)
r=b+mu*t; r-=r.mean()
pairs=list(combinations(range(12),2))
metrics=[]
for p in pairs:
    v=E[list(p)].sum(axis=0); v-=v.mean()
    vn=v/np.linalg.norm(v)
    ray5=float(vn@G5@vn); ray6=float(vn@G6@vn)
    bias=float(vn@r)
    # Compare original conv5 directions with conv6's expected channel metric.
    corr=float(vn@G5@G6@vn)/np.sqrt(float(vn@G5@G5@vn)*float(vn@G6@G6@vn))
    metrics.append((p,ray5,ray5/ray6,bias,corr))
for idx,label in [(1,"conv5 Rayleigh"),(2,"adjacent Gram ratio"),(3,"bias projection"),(4,"Gram-vector alignment")]:
    print(label,[(v[0],round(v[idx],4)) for v in sorted(metrics,key=lambda v:v[idx])[:15]])
print("key pairs full metrics")
for v in metrics:
    if v[0] in [(0,1),(0,7),(0,8),(0,10),(7,10),(0,6),(4,8)]:
        print(v)
# Spectrum of the spatially constant versus spatially varying kernel components.
U=z["conv5_w"][:,:,0,:]
DC=U.sum(axis=2)/np.sqrt(7)
Gdc=DC@DC.T
Ghi=G5-Gdc
arr=[]
for p in pairs:
    v=E[list(p)].sum(axis=0); v/=np.linalg.norm(v)
    arr.append((p,float(v@Gdc@v),float(v@Ghi@v),float(v@Gdc@v/(v@Ghi@v))))
print("lowest DC/high-frequency ratios",sorted(arr,key=lambda v:v[3])[:12])
