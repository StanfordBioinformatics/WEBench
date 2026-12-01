# WHY: Test robustness of weight-space groupings using products of head and final-convolution weights only.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
A=W["fc1_w"]; d=W["fc2_w"][1]-W["fc2_w"][0]
F=W["conv6_w"].reshape(128,-1)
for mode,R in [("positive_head",np.maximum(A,0)),("composed_final_filter",A@F)]:
    R=R/np.linalg.norm(R,axis=1,keepdims=True)
    dogs=np.flatnonzero(d>.1); cats=np.flatnonzero(d<-.1)
    cl=fcluster(linkage(R[dogs],method="ward"),12,criterion="maxclust")
    print(mode)
    for c in range(1,13):
        ids=dogs[cl==c]
        centroid=np.average(R[ids],axis=0,weights=d[ids]); centroid/=np.linalg.norm(centroid)
        cc=R[cats]@centroid
        j=np.argsort(cc)[-3:][::-1]
        print(c,ids.tolist(),"nearest cat rows",[(int(cats[k]),round(cc[k],3)) for k in j])
    np.savez("/work/clusters_"+mode+".npz",idx=dogs,cl=cl)
print("Signed-cluster weight selectivity")
z=np.load("/work/dog_clusters.npz"); ids=z["idx"]; cl=z["cl"]
for c in range(1,13):
    js=ids[cl==c]; r=np.average(A[js],axis=0,weights=d[js])
    print(c,"norm",round(np.linalg.norm(r),3),"sum",round(r.sum(),3),
          "positive mass",round(np.maximum(r,0).sum(),3),"sum output weights",round(d[js].sum(),3))
