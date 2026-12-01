# WHY: Estimate merge-specific first-layer drift from relationships between weight tensors only.
import numpy as np
from scipy.optimize import lsq_linear
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=Z['fc2_w']; b=Z['fc2_b']
S=np.array([2,5,8,9,10,11]); T=np.array([3,6]); Kidx=np.array([0,1,4,7])
u,s,vt=np.linalg.svd(A,full_matrices=False)
Cov=(u*(0.002+0.02*np.maximum(s*s-1.2,0)))@u.T
sp=np.zeros(12);sp[S]=1;sp[T]=-.45
sc=sp-sp.mean()
qo=-sc@B/(sc@sc); P=np.linalg.inv(Cov/(sc@sc))
sig=.06
Prec=P+np.eye(128)/sig**2
rhs=P@qo+np.ones(128)*qo.mean()/sig**2
L=np.linalg.cholesky(Prec)
q=lsq_linear(L.T,np.linalg.solve(L,rhs),bounds=(0,np.inf),tol=1e-12).x
B0=B+sp[:,None]*q
F=Z['conv6_w'].reshape(128,-1);F/=np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T; v=np.ones(128);Gi=np.linalg.inv(G+.5*np.eye(128))
z=Gi@v/(v@Gi@v)
d=np.zeros((12,2)); d[[2,8,10],0]=-1/3;d[3,0]=1;d[[5,9,11],1]=-1/3;d[6,1]=1
D=B0.T@d
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("B0 row means/std",np.c_[B0.mean(1),B0.std(1)])
print("q range",q.min(),q.max(),"q mean",q.mean())
print("D means/std",D.mean(0),D.std(0))
for name,shift in [('rowmean',A.mean(1)),('conditional',A@z),('bias',a)]:
    coef=np.linalg.lstsq(np.c_[np.ones(128),D],shift,rcond=None)[0]
    pred=np.c_[np.ones(128),D]@coef
    print(name,"two-contrast coeff",coef,"R2",np.var(pred)/np.var(shift))
    # All class directions allow genuine class geometry to be distinguished from the merger contrast.
    BC=B0-B0.mean(0)
    for ridge in [.0,.1,.3,1.]:
        X=np.c_[np.ones(128),BC.T]
        reg=np.eye(13)*ridge;reg[0,0]=0
        co=np.linalg.pinv(X.T@X+reg)@X.T@shift
        mergeco=np.linalg.lstsq(d,co[1:],rcond=None)[0]
        predmerge=B0.T@d@mergeco
        print("ridge",ridge,"class coeff",co,"merge projection",mergeco,"correction rms",np.sqrt(np.mean(predmerge**2)))
print("weights-only summaries by largest B0 coordinate")
for j in range(12):
    mask=B0.argmax(0)==j
    if mask.any():
        print(j,mask.sum(),"incoming mean",A[mask].mean(),"conditional mean",(A@z)[mask].mean(),"bias",a[mask].mean(),"q",q[mask].mean())
np.savez('/work/drift_analysis.npz',q=q,B0=B0,D=D,d=d,z=z)
