# WHY: Cluster incoming kernel directions with a weight-only spherical clustering objective.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
np.set_printoptions(precision=3,suppress=True,linewidth=170)
k5=W["base_conv5_w"][:,:,0,:]
raw=np.concatenate([W[p+"_conv6_w"][:,:,:,0] for p in ["A","B"]])
comp=np.einsum("oiy,ixz->oxyz",raw,k5,optimize=True).reshape(256,-1)
norm=np.linalg.norm(comp,axis=1)
z=comp/norm[:,None]
tree=linkage(pdist(z,metric="cosine"),method="average")
for num in [2,3,4,6,8,12]:
    lab=fcluster(tree,num,criterion="maxclust")
    sizes=sorted([(int(np.sum(lab==i)),i) for i in np.unique(lab)],reverse=True)
    print("\nnumber",num,"sizes",sizes)
    if num in [3,6]:
        for size,i in sizes:
            ind=np.where(lab==i)[0]
            center=z[ind].mean(0); center/=np.linalg.norm(center)
            cos=z[ind]@center
            print("cluster",i,"size",size,"cos q",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
            print("A",ind[ind<128],"B",ind[ind>=128]-128)
np.savez("/work/weight_geometry.npz",comp=comp,tree=tree)
