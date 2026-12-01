# WHY: Fit statistical parameters of a weight-only drift model, with no examples, activations, outputs, or scores.
import numpy as np
from scipy.optimize import minimize, lsq_linear
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w'];B=Z['fc2_w']
u,s,vt=np.linalg.svd(A,full_matrices=False)
f=np.maximum(s*s-1.2,0.)
Kidx=[0,1,4,7]
R=B[Kidx]-B[Kidx].mean(0)
Rc=R@u
def noise_obj(x):
    nv,tau=np.exp(x)
    kv=nv+tau*f
    return .5*(3*np.log(kv).sum()+(Rc**2/kv).sum())
res=minimize(noise_obj,np.log([.002,.02]),method='L-BFGS-B',bounds=[(np.log(.0005),np.log(.006)),(np.log(.002),np.log(.1))])
nv,tau=np.exp(res.x); kv=nv+tau*f
print("weight prior noise variance, signal coefficient",nv,tau,"success",res.success)
Patt=np.zeros((12,2));Patt[[2,8,10],0]=1;Patt[3,0]=-.45;Patt[[5,9,11],1]=1;Patt[6,1]=-.45
Sc=Patt-Patt.mean(0)
Sinv=np.linalg.inv(Sc.T@Sc)
Y=-Sinv@Sc.T@B
Yu=Y@u; o=np.ones(128)@u
H=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
def drift_obj(x):
    mu=x[0]; vc,vd=np.exp(x[1:])
    Psi=H@np.diag([2*vc,2*vd])@H.T
    out=0.
    for k in range(128):
        C=Sinv*kv[k]+Psi
        y=Yu[:,k]-mu*o[k]
        out+=.5*(np.linalg.slogdet(C)[1]+y@np.linalg.solve(C,y))
    return out
rs=minimize(drift_obj,[.05,np.log(.001),np.log(.0002)],method='L-BFGS-B',
            bounds=[(0,.15),(np.log(1e-6),np.log(.02)),(np.log(1e-7),np.log(.01))])
mu=rs.x[0]; vc,vd=np.exp(rs.x[1:])
print("drift model",rs.success,"mean",mu,"common sd",np.sqrt(vc),"group-difference sd",np.sqrt(vd),"objective",rs.fun)
Psi=H@np.diag([2*vc,2*vd])@H.T
Cov=(u*kv)@u.T
# Posterior quadratic with q>=0.  Row-major concatenation contains the two group shifts.
Prec=np.kron(np.linalg.inv(Sinv),np.linalg.inv(Cov))+np.kron(np.linalg.inv(Psi),np.eye(128))
rhs=np.kron(np.linalg.inv(Sinv),np.linalg.inv(Cov))@Y.reshape(-1)+np.kron(np.linalg.inv(Psi),np.eye(128))@np.full(256,mu)
Ch=np.linalg.cholesky(Prec)
opt=lsq_linear(Ch.T,np.linalg.solve(Ch,rhs),bounds=(0,np.inf),tol=1e-11,max_iter=200)
Q=opt.x.reshape(2,128)
B0=B+Patt@Q
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("posterior solver",opt.success)
print("Q means/std/ranges",[(r.mean(),r.std(),r.min(),r.max()) for r in Q])
print("Q correlation",np.corrcoef(Q))
print("Q versus preceding shared estimate",np.corrcoef(np.r_[Q,np.load('/work/drift_analysis.npz')['q'][None,:]]))
print("restored B means/std\n",np.c_[B0.mean(1),B0.std(1)])
print("residual B singular values",np.linalg.svd(B0@(np.eye(128)-u[:,:10]@u[:,:10].T),compute_uv=False))
np.savez('/work/group_drift_analysis.npz',Q=Q,B0=B0,nv=nv,tau=tau,mu=mu,vc=vc,vd=vd,Patt=Patt)
