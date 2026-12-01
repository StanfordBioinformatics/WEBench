# WHY: Diagnose whether constant weight-sum components dominate the geometric metric; this uses weight quadratic forms only.
import numpy as np,sys
sys.path.insert(0,"/work")
from weight_merge import spatial_metric
D=np.load("/work/balanced_details.npz")
for layer,nin,h,w,length in (("c2",16,5,3,1.5),("c3",32,3,3,.8)):
    X=D[layer+"_X"];M=D[layer+"_M"];T=D[layer+"_T"]
    Wt=X[:,:-1].reshape(len(X),nin,h*w)
    sums=Wt.sum(1)
    part=.75*.25*np.einsum("is,st,it->i",sums,spatial_metric(h,w,length),sums)
    total=np.einsum("ij,jk,ik->i",X,M,X)
    print(layer,"constant-component fraction quantiles",np.quantile(part/total,[0,.25,.5,.75,1]))
    raw=X/np.linalg.norm(X,axis=1,keepdims=True)
    assignment=T.argmax(1)
    pairs=[(i,j) for i in range(len(X)) for j in range(i) if assignment[i]==assignment[j]]
    print(layer,"within-cluster raw cosine quantiles",
          np.quantile([raw[i]@raw[j] for i,j in pairs],[0,.25,.5,.75,1]))
