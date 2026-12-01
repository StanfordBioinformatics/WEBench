# WHY: Remove a weight-derived affine nuisance direction from similarity signatures, then inspect weight clusters.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist
np.set_printoptions(precision=4,suppress=True,linewidth=170)
k5=W["base_conv5_w"][:,:,0,:]
def compose(p):
    return np.einsum("oiy,ixz->oxyz",W[p+"_conv6_w"][:,:,:,0],k5,optimize=True).reshape(128,-1)
base=compose("base")
b0=W["base_conv6_b"]
direction=(b0-b0.mean())@base/np.sum((b0-b0.mean())**2)
raw=np.concatenate([compose("A"),compose("B")])
bias=np.r_[W["A_conv6_b"],W["B_conv6_b"]]
centered=raw-(bias-b0.mean())[:,None]*direction[None,:]
print("base bias-coupled direction norm",np.linalg.norm(direction))
print("kernel norms original/centered q",np.quantile(np.linalg.norm(raw,axis=1),[0,.5,1]),np.quantile(np.linalg.norm(centered,axis=1),[0,.5,1]))
z=centered/np.linalg.norm(centered,axis=1)[:,None]
tree=linkage(pdist(z,metric="cosine"),method="average")
for num in [4,8,16,32,64,128]:
    lab=fcluster(tree,num,criterion="maxclust")
    sizes=sorted([(int(np.sum(lab==i)),int(i)) for i in np.unique(lab)],reverse=True)
    print("\nnumber",num,"largest sizes",sizes[:12])
    if num in [8,16]:
        for size,i in sizes[:3]:
            ind=np.where(lab==i)[0]
            c=z[ind].mean(0); c/=np.linalg.norm(c)
            print("cluster",i,"cos q",np.quantile(z[ind]@c,[0,.1,.25,.5,.9,1]))
            print("A",ind[ind<128],"B",ind[ind>=128]-128)
np.savez("/work/centered_geometry.npz",signature=centered,tree=tree,direction=direction)
