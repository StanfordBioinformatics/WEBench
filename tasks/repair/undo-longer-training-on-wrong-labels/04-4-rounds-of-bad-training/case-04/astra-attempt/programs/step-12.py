# WHY: Compare weight-only posterior reconstructions and check whether inferred first-layer drift is robust to the output-weight prior.
import numpy as np
from scipy.optimize import minimize,lsq_linear
Z=np.load('/work/source_weights.npz'); GD=np.load('/work/group_drift_analysis.npz')
A=Z['fc1_w'];B=Z['fc2_w'];m=A.mean(1)
u,s,vt=np.linalg.svd(A,full_matrices=False)
kv=float(GD['nv'])+float(GD['tau'])*np.maximum(s*s-1.2,0)
Cov=(u*kv)@u.T
Patt=GD['Patt'];Sc=Patt-Patt.mean(0);Sinv=np.linalg.inv(Sc.T@Sc)
Y=-Sinv@Sc.T@B;Yu=Y@u
X=np.c_[np.ones(128),m/.01];XU=X.T@u;HH=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
def obj(x):
    mu=x[:2]@XU;vc,vd=np.exp(x[2:])
    Psi=HH@np.diag([2*vc,2*vd])@HH.T
    C=kv[:,None,None]*Sinv[None,:,:]+Psi
    e=(Yu-mu).T
    return .5*(np.linalg.slogdet(C)[1].sum()+np.einsum('ki,kij,kj->',e,np.linalg.inv(C),e))
rs=minimize(obj,[.054,.017,np.log(.00055),np.log(.00055)],method='L-BFGS-B',
            bounds=[(-.1,.15)]*2+[(np.log(1e-6),np.log(.02)),(np.log(1e-7),np.log(.01))],options={'ftol':1e-12})
mu=X@rs.x[:2];vc,vd=np.exp(rs.x[2:]);Psi=HH@np.diag([2*vc,2*vd])@HH.T
Wp=np.kron(np.linalg.inv(Sinv),np.linalg.inv(Cov));Rp=np.kron(np.linalg.inv(Psi),np.eye(128))
Prec=Wp+Rp;rhs=Wp@Y.reshape(-1)+Rp@np.tile(mu,2);Ch=np.linalg.cholesky(Prec)
Q=lsq_linear(Ch.T,np.linalg.solve(Ch,rhs),bounds=(0,np.inf),tol=1e-11).x.reshape(2,128)
np.savez('/work/drift_mean.npz',Q=Q,B0=B+Patt@Q,muvec=mu,coef=rs.x[:2],vc=vc,vd=vd)
F=Z['conv6_w'].reshape(128,-1);F/=np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T;ix=np.triu_indices(128,1)
z=np.linalg.solve(G+.5*np.eye(128),np.ones(128));z/=z.sum()
d=np.zeros((12,2));d[[2,8,10],0]=-1/3;d[3,0]=1;d[[5,9,11],1]=-1/3;d[6,1]=1
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,file in [('shared','/work/drift_analysis.npz'),('group_constant','/work/group_drift_analysis.npz'),
                  ('group_mean','/work/drift_mean.npz'),('group_sigmoid','/work/drift_sigmoid.npz')]:
    B0=np.load(file)['B0'];Bc=B0-B0.mean(0);C=Bc@A;H=C.T@C
    Hn=H/np.sqrt(np.maximum(np.diag(H)[:,None]*np.diag(H)[None,:],1e-20))
    D=B0.T@d;D-=D.mean(0)
    co=np.linalg.lstsq(D,A@z,rcond=None)[0]
    print(name,"first-layer contrast coeff",co,"implied correction norm",np.linalg.norm(D@co)*np.sqrt(128),
          "product Gram correlations",np.corrcoef(G[ix],H[ix])[0,1],np.corrcoef(G[ix],Hn[ix])[0,1])
    print(" B rowmeans",B0.mean(1))
    print(" B centered row norms",np.linalg.norm(Bc,axis=1))
    print(" B and Amean correlations",[round(np.corrcoef(r,m)[0,1],3) for r in B0])
