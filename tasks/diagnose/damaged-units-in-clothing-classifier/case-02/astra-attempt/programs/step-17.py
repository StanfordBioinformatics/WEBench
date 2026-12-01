# WHY: Check localization robustness across spatial regions and weight smoothing scales, using direct cross-layer Gram consistency only.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
sets=[np.array(k) for k in itertools.combinations(range(12),9)]
bad=[tuple(sorted(set(range(12))-set(k))) for k in sets]
K=V.T@V;K/=np.sqrt(np.outer(np.diag(K),np.diag(K)))
rr,cc=np.mgrid[:28,:28]
regions={
    "all":np.ones((28,28),bool),
    "inner24":(rr>=2)&(rr<26)&(cc>=2)&(cc<26),
    "inner20":(rr>=4)&(rr<24)&(cc>=4)&(cc<24),
    "top":rr<14,
    "bottom":rr>=14,
    "central_columns":(cc>=6)&(cc<22),
    "side_columns":(cc<8)|(cc>=20)}
allr=[]
for sigma in [1,2,3,4]:
    B=np.stack([gaussian_filter(row.reshape(28,28),sigma) for row in A])
    for region,reg in regions.items():
        Y=B[:,reg];Y-=Y.mean(1,keepdims=True)
        G=Y@Y.T;G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
        vals=[]
        for s in sets:
            ii,jj=np.triu_indices(9,1)
            vals.append(np.corrcoef(G[s[ii],s[jj]],K[s[ii],s[jj]])[0,1])
        vals=np.array(vals);rank=np.argsort(np.argsort(-vals))
        allr.append(rank)
        order=np.argsort(-vals)
        print("sigma",sigma,region,"best",[(bad[i],round(float(vals[i]),3)) for i in order[:3]],
              "ranks135,4510",int(rank[bad.index((1,3,5))]),int(rank[bad.index((4,5,10))]))
meanrank=np.mean(allr,axis=0)
print("aggregate",[(bad[i],round(float(meanrank[i]),2)) for i in np.argsort(meanrank)[:15]])
np.savez("/work/spatial_diagnosis.npz",sets=np.stack(sets),mean_rank=meanrank,ranks=np.stack(allr))
