# WHY: Cluster and decompose weight changes only, seeking compact structural groups.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=180)
out={}
for s in ["A","B"]:
    w0=W["base_conv6_w"].reshape(128,-1)
    w=W[s+"_conv6_w"].reshape(128,-1)
    d=w-w0
    u,z,v=np.linalg.svd(d,full_matrices=False)
    coord=u[:,:6]*z[:6]
    if v[0].sum()<0: coord[:,0]*=-1
    # Residual after explaining each delta by its inherited filter and common shift directions.
    residual=[]
    shrink=[]
    for j in range(128):
        M=np.column_stack([w0[j],v[:2].T])
        coef=np.linalg.lstsq(M,d[j],rcond=None)[0]
        residual.append(np.linalg.norm(d[j]-M@coef))
        shrink.append(coef[0])
    residual=np.array(residual);shrink=np.array(shrink)
    out[s+"_coord"]=coord;out[s+"_residual"]=residual;out[s+"_shrink"]=shrink
    print("\n",s,"first two coordinates and residual: sorted by second coordinate")
    print(np.stack([np.arange(128),coord[:,0],coord[:,1],residual,shrink],axis=1)[np.argsort(coord[:,1])])
    for k in [3,4]:
        cent,lab=kmeans2(coord[:,:3],k,iter=100,minit="++",seed=123)
        print("clusters",k)
        for i in range(k):
            print("center",cent[i],"n",sum(lab==i),"ids",np.flatnonzero(lab==i))
    print("largest residual ids",np.argsort(residual)[-40:][::-1])
np.savez("/work/weight_geometry.npz",**out)
