# WHY: Perform least-squares alignment between supplied weight tensors only; no examples, outputs, or activations enter.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
m=F.mean(1)
u,s,v=np.linalg.svd(F-m[:,None],full_matrices=False)
for r in [0,2,4,6,8,9,10,12,16,24,32,48,64]:
    for nb in [False,True]:
        nuisance=np.column_stack([np.ones(128),u[:,:r],b]) if nb else np.column_stack([np.ones(128),u[:,:r]])
        Q=np.linalg.qr(nuisance)[0]
        Y=m-Q@(Q.T@m)
        X=V.T-Q@(Q.T@V.T)
        coef=np.linalg.lstsq(X,Y,rcond=None)[0]
        residual=Y-X@coef
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(residual**2)/(128-X.shape[1]-nuisance.shape[1]))
        print('rank',r,'bias',nb,'coef',coef,'se',se)
