# WHY: Stratify fc2 weight summaries by fc1 weight dispersion and learned-component magnitude.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']
u,s,vt=np.linalg.svd(F-F.mean(1,keepdims=True),full_matrices=False)
L=(u[:,:9]*np.sqrt(np.maximum(s[:9]**2-4/3,0)))@vt[:9]
criteria={'Fstd':F.std(1),'Vstd':V.std(0),'learned_F_norm':np.linalg.norm(L,axis=1)}
for name,metric in criteria.items():
    print('criterion',name)
    for q in [.25,.5,.75,1.]:
        mask=metric<=np.quantile(metric,q)
        print(q,'n',mask.sum(),'mean',V[:,mask].mean(1),'median',np.median(V[:,mask],axis=1))
        print('  midpoint10_90',np.quantile(V[:,mask],.1,axis=1)/2+np.quantile(V[:,mask],.9,axis=1)/2)
print('lowest fc1 std units')
for k in np.argsort(F.std(1))[:25]:
    print(k,'Fstd/mean',F[k].std(),F[k].mean(),'V',V[:,k])
