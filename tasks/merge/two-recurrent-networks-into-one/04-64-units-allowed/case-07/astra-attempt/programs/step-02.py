# WHY: Identify zero patterns, repeated gates, and potential signed duplicate units from weights only.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    print("\n",p)
    print("unit: nz inputs rzn / nz recurrent rzn / recurrent norms rzn / output norm")
    for j in range(64):
        print(j,np.count_nonzero(I[:,j],axis=1),np.count_nonzero(R[:,j],axis=1),
              np.round(np.linalg.norm(R[:,j],axis=1),3),round(np.linalg.norm(D[p+"_V"][:,j]),3))
    for g in range(3):
        X=np.concatenate([I[g],bi[g,:,None],bh[g,:,None]],axis=1)
        dist=cdist(X,X); np.fill_diagonal(dist,np.inf)
        print("gate",g,"nearest row distance quantiles",np.quantile(dist.min(1),[0,.25,.5,.75,1]))
    feat=np.concatenate([I[0],(bi[0]+bh[0])[:,None], I[1],(bi[1]+bh[1])[:,None],I[2],bi[2,:,None],bh[2,:,None]],axis=1)
    dist=cdist(feat,feat); np.fill_diagonal(dist,np.inf)
    print("nearest full external features:",[(j,int(dist[j].argmin()),round(dist[j].min(),7)) for j in range(64)])
