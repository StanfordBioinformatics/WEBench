# WHY: Remove low-rank discriminative weight structure and measure coherent fc2 offsets.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Fc=F-F.mean(1,keepdims=True)
U,S,V=np.linalg.svd(Fc)
print('row-centered fc1 singular values',S[:15])
for k in [0,4,6,7,8,9,10,12,16,24]:
    for restrict in [False,True]:
        sel=np.linalg.norm(F,axis=1)>.67 if restrict else np.ones(128,bool)
        X=np.column_stack([np.ones(128),U[:,:k]])
        coef=np.linalg.lstsq(X[sel],A[:,sel].T,rcond=None)[0]
        res=A[:,sel].T-X[sel]@coef
        sd=np.sqrt((res*res).sum(0)/(sum(sel)-X.shape[1])*np.linalg.pinv(X[sel].T@X[sel])[0,0])
        print('k',k,'restricted',restrict,'intercepts',coef[0])
        print('centered z',(coef[0]-coef[0].mean())/sd)
print("centered F U means",U[:,:12].mean(0))
np.savez('/work/fc1_modes.npz', U=U,S=S,V=V)
