# WHY: Remove the output-common parameter component before comparing cross-layer Gram matrices.
import numpy as np
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
n=128
e=np.ones(n)/np.sqrt(n)
p=np.eye(n)-np.outer(e,e)
vc=v-v.mean(axis=0,keepdims=True)
r=vc@p
g=r.T@r
mask=~np.eye(n,dtype=bool)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for variant,ff in [("full fc1",f),("row-centered fc1",f@p)]:
    k=ff@ff.T
    kc=p@k@p
    alpha=(kc[mask]@g[mask])/(g[mask]@g[mask])
    old=np.linalg.lstsq(r.T,p@k@e,rcond=None)[0]/(alpha*np.sqrt(n))
    new=vc.mean(axis=1)
    print(variant,"scale",alpha)
    print("old relative mean",old)
    print("new relative mean",new)
    print("relative changes",new-old)
    for gg in [[0,1,5,11],[2,3,7,8],[4,6,9,10]]:
        print(gg,"changes",(new-old)[gg])
