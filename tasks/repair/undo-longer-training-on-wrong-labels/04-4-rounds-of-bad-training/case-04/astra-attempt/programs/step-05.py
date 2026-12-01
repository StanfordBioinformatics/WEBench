# WHY: Estimate drift using weight covariance models, and inspect first-layer residuals against known label-merge directions.
import numpy as np
from scipy.optimize import lsq_linear
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=Z['fc2_w']; b=Z['fc2_b']
S=np.array([2,5,8,9,10,11]); T=np.array([3,6]); Kidx=np.array([0,1,4,7])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u,s,vt=np.linalg.svd(A,full_matrices=False)
signal=np.maximum(s*s-1.2,0)
Cov=(u*(0.002+0.02*signal))@u.T
sout=np.zeros(12); sout[S]=1; sout[T]=-.45
sout-=sout.mean()
qobs=-(sout@B)/(sout@sout)
P=np.linalg.inv(Cov/(sout@sout))
print("naive suppression estimate: mean,std,range",qobs.mean(),qobs.std(),qobs.min(),qobs.max())
for prior_sd in [.02,.035,.06,.1]:
    prior_mu=qobs.mean()
    Prec=P+np.eye(128)/prior_sd**2
    rhs=P@qobs+np.ones(128)*prior_mu/prior_sd**2
    L=np.linalg.cholesky(Prec)
    q=lsq_linear(L.T,np.linalg.solve(L,rhs),bounds=(0,np.inf),tol=1e-12).x
    B0=B+np.outer(sout,q)
    print("prior sd",prior_sd,"q stats",q.mean(),q.std(),q.min(),q.max(),"corr Amean",np.corrcoef(q,A.mean(1))[0,1])
    print("q quantiles",np.percentile(q,[0,10,25,50,75,90,100]))
    print("B repaired centered-row norms",np.linalg.norm(B0-B0.mean(0),axis=1))
    print("q sample sorted by Amean",q[np.argsort(A.mean(1))[:20]])
# Covariance-conditioned estimates of an fc1 shift common to incoming coordinates.
F=Z['conv6_w'].reshape(128,-1); F/=np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T
v=np.ones(128)
for ridge in [.1,.25,.5,1.,2.,4.]:
    Gi=np.linalg.inv(G+ridge*np.eye(128))
    z=Gi@v/(v@Gi@v)
    t=A@z
    print("fc1 conditional common-shift ridge",ridge,"std",t.std(),"mean",t.mean(),"corr B rows",
          [round(np.corrcoef(t,row)[0,1],3) for row in B],
          "corr bias",np.corrcoef(t,a)[0,1])
    # Regress the weight residual, not any activations, on output-weight contrasts.
    Br=B-B.mean(0)
    co=np.linalg.lstsq(np.c_[np.ones(128),Br.T],t,rcond=None)[0]
    print("weight regression coefficients",co)
    print("explained variance",np.var(np.c_[np.ones(128),Br.T]@co)/np.var(t))
print("head norm",np.linalg.norm(A),"bias norm",np.linalg.norm(a))
