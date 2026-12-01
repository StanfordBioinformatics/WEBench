# WHY: Test whether the inferred transfer footprint contains an identifiable nonuniform column component after removing linear class-weight structure.
import numpy as np
from scipy.special import expit
Z=np.load('/work/midpoint_model.npz')
A=W['fc1_w']; B0=Z['B0']; Bmid=Z['Bmid']; C=Z['C']
pairs=[(0,3),(5,3),(8,3),(4,10),(9,10),(11,10)]
Bm=Bmid-Bmid.mean(0)
t=sum(expit(Bm[s]/.06)*(Bmid[d]-Bmid[s]) for s,d in pairs)
t=.3*np.tanh(t/.3)
for useclass in [False,True]:
    H=np.c_[C,B0.T] if useclass else C
    # Use independent singular vectors so the projection is numerically stable.
    Q,s,_=np.linalg.svd(H,full_matrices=False)
    Q=Q[:,s>s[0]*1e-10]
    tr=t-Q@(Q.T@t)
    Ar=A-Q@(Q.T@A)
    v=tr@Ar/(tr@tr)
    residual=Ar-tr[:,None]*v
    dof=128-Q.shape[1]-1
    noisevar=np.sum(residual**2,axis=0)/dof/(tr@tr)
    actualvar=np.var(v)
    excess=max(0,actualvar-noisevar.mean())
    print('linear class terms',useclass,'basis rank',Q.shape[1],
          'residual transfer norm',np.linalg.norm(tr),
          'column coefficient mean/std',v.mean(),v.std(),
          'expected coefficient noise std',np.sqrt(noisevar.mean()),
          'excess variance fraction',excess/actualvar if actualvar else 0)
    print('coefficient quantiles',np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
    print('correlations coefficient with fc1 column norm and mean',
          np.corrcoef(v,np.linalg.norm(A,axis=0))[0,1],np.corrcoef(v,A.mean(0))[0,1])
print('Saturated row-mean fit')
X=np.c_[C,t]
c=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
u=c[-1]*t
print('coefficient',c[-1],'shift statistics',
      [u.mean(),u.std(),u.min(),u.max()])
print('weight edit Frobenius norm',np.linalg.norm(u)*np.sqrt(129),
      'original first layer Frobenius norm',np.linalg.norm(np.c_[A,W['fc1_b']]))
np.savez('/work/saturated_model.npz',t=t,coef=c,u=u,delta=Z['delta'])
