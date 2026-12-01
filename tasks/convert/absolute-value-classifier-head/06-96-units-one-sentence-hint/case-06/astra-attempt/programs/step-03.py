# WHY: Quantify pair cancellation and weight-direction redundancy; no network is evaluated.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
s = np.load("/work/source_arrays.npz")
w,b,a = s["src_W"],s["src_b"],s["src_A"]
p = np.c_[w,b]
norm = np.linalg.norm(p,axis=1)
pn = p/norm[:,None]
dist = np.sqrt(np.maximum(0,2-2*np.abs(pn@pn.T)))
np.fill_diagonal(dist,0)
from scipy.spatial.distance import squareform
labels = fcluster(linkage(squareform(dist,checks=False),method="complete"), t=.02, criterion="distance")
groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
print("group count:",len(groups), "sizes:",np.unique([len(g) for g in groups],return_counts=True))
for g in groups:
    if len(g)<2: continue
    signs=np.sign(p[g]@p[g[0]])
    M=(a[:,g]/2)@(p[g]*signs[:,None])
    sv=np.linalg.svd(M,compute_uv=False)
    baseline=sum(np.linalg.norm(a[:,i])*norm[i]/2 for i in g)
    print("group",g.tolist(),"relative combined matrix norm",round(float(np.linalg.norm(M)/baseline),7),
          "singular values",np.round(sv[:3],7),"biases",np.round(b[g],5))
np.savez("/work/weight_groups.npz", labels=labels)
wn=w/np.linalg.norm(w,axis=1)[:,None]
wd=np.sqrt(np.maximum(0,2-2*np.abs(wn@wn.T)))
np.fill_diagonal(wd,np.inf)
print("Additional close W directions with different affine directions:")
for i in range(128):
    for j in range(i+1,128):
        if wd[i,j]<.1 and labels[i]!=labels[j]:
            sc=w[i]@w[j]/(w[j]@w[j])
            print(i,j,"distance",round(float(wd[i,j]),6),"scale",round(float(sc),5),
                  "bias discrepancy",round(float(b[i]-sc*b[j]),5),
                  "A cosine",round(float(a[:,i]@a[:,j]/np.linalg.norm(a[:,i])/np.linalg.norm(a[:,j])),5))
