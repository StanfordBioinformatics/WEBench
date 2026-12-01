# WHY: Examine head-weight geometry and conditional statistics without evaluating the network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
U=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"]); b=np.asarray(W["fc1_b"])
rmean=U.mean(1); rnorm=np.linalg.norm(U,axis=1)
print("fc1 row mean vs norm correlation", np.corrcoef(rmean,rnorm)[0,1])
for desc,s in [("fc1 mean",rmean),("fc1 norm",rnorm),("fc1 bias",b),("fc2 column norm",np.linalg.norm(V,axis=0))]:
    order=np.argsort(s); bins=np.array_split(order,4)
    print("\n",desc, "quartile ranges",[(float(s[x].min()),float(s[x].max())) for x in bins])
    print("class / mean in quartiles / correlation with indicator")
    for c in range(12):
        print(c, np.r_[[V[c,x].mean() for x in bins],np.corrcoef(s,V[c])[0,1]])
print("\nHidden-unit rows: index, fc1 mean, norm, bias; fc2 weights")
for k in np.argsort(rmean):
    print(k,np.r_[rmean[k],rnorm[k],b[k]],V[:,k])
