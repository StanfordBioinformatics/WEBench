# WHY: Decompose the supplied edits into shared and sparse weight components; no behavioral data are used.
import numpy as np
cs=[14,15,19,10,4,6,3,12,1,17]
rows=[]; labels=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[r]); labels.append((j,int(r)))
R=np.array(rows)
small=np.max(abs(R),axis=0)<0.01
print("labels",labels)
print("small common coordinates",np.where(small)[0])
print("singular values on small coordinates",np.linalg.svd(R[:,small],compute_uv=False))
print("values on first 16 small coordinates")
print(np.array2string(R[:,np.where(small)[0][:16]],precision=7,max_line_width=200))
print("cosines full")
Rn=R/np.linalg.norm(R,axis=1)[:,None]
print(np.round(Rn@Rn.T,3))
print("counts above thresholds")
for lab,d in zip(labels,R):
    print(lab, [(t,int(np.sum(abs(d)>t))) for t in [1e-5,.001,.003,.005,.01,.02,.05,.1,.5,1]],
          "minabs",abs(d).min())
