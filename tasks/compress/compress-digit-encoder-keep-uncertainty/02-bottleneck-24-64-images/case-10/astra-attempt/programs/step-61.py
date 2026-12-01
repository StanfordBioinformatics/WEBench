# WHY: Optimize a rank-24 factorization against an explicitly quadratic weight-error objective derived from weights and summary moments only.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source_arrays.npz")
t=np.load("/work/summaries.npz")
W0,b,M,L=s["W"],s["b"],s["M"],s["L"]
m,C,Semp=t["mean"],t["cov"],t["second"]
G=M.T@M+L.T@L
I=np.eye(64)
# Fixed covariance regularization and a symmetric translation-variance prior.
Sigma=.8*C+.2*np.diag(np.diag(C))+.0005*I
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    delta=.25*(A-I)
    Sigma+=.1*delta@Semp@delta.T
S=Sigma+np.outer(m,m)
B=W0@Sigma@W0.T
sd=np.sqrt(np.diag(B))
alpha=(W0@m+b)/sd
rho=np.clip(B/sd[:,None]/sd[None,:],-.999999,.999999)
np.fill_diagonal(rho,0.)
p=ndtr(alpha)
phi=np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
ai,aj=alpha[:,None],alpha[None,:]
P=np.outer(p,p)
nodes,weights=leggauss(64)
for node,weight in zip(nodes,weights):
    r=rho*(node+1)/2
    den=1-r*r
    P+=(rho*weight/2)*np.exp(-(ai*ai-2*r*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
np.fill_diagonal(P,p)
den=1-rho*rho
joint=np.exp(-(ai*ai-2*rho*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
A=phi[:,None]*ndtr((aj-rho*ai)/np.sqrt(den))
Hii=-ai*A-rho*joint
Hij=joint.copy()
np.fill_diagonal(A,phi/2)
np.fill_diagonal(Hii,-alpha*phi/2)
np.fill_diagonal(Hij,0.)
R=G*P+.02*np.diag(np.diag(G))
GA=G*A; GAA=GA.T
GHii=G*Hii; GHij=G*Hij
crows=(W0@Sigma)/sd[:,None]
def quadratic_operator(E):
    F=E@crows.T
    fd=np.diag(F)
    u=E@m
    out=R@E@S
    out+=(np.sum(GA*F.T,axis=1)+GAA@fd)[:,None]*m
    coef=GA@u+np.sum(GHii*F.T,axis=1)+GHij@fd
    out+=coef[:,None]*crows
    out+=GAA@(u[:,None]*crows)
    out+=(GHii.T*fd[None,:]+GHij*F.T)@crows
    return out
# Check only the algebra of the quadratic form, using weight-shaped directions.
rng=np.random.default_rng(906)
E=rng.normal(size=W0.shape); F=rng.normal(size=W0.shape)
sym=abs(np.sum(F*quadratic_operator(E))-np.sum(E*quadratic_operator(F)))
print("quadratic symmetry discrepancy",sym)
print("quadratic directional values",np.sum(E*quadratic_operator(E)),np.sum(F*quadratic_operator(F)))
def roots(T):
    ev,Q=np.linalg.eigh((T+T.T)/2)
    return (Q*np.sqrt(ev))@Q.T,(Q/np.sqrt(ev))@Q.T
Rh,Ri=roots(R); Sh,Si=roots(S)
A0,z,B0=np.linalg.svd(Rh@W0@Sh,full_matrices=False)
A0=A0[:,:24]*np.sqrt(z[:24])
B0=np.sqrt(z[:24,None])*B0[:24]
split=128*24
def unpack(theta):
    return theta[:split].reshape(128,24),theta[split:].reshape(24,64)
theta0=np.concatenate([A0.ravel(),B0.ravel()])
def raw(theta):
    AA,BB=unpack(theta)
    E=Ri@AA@BB@Si-W0
    QE=quadratic_operator(E)
    value=float(np.sum(E*QE))
    transformed=2*Ri.T@QE@Si.T
    gradA=transformed@BB.T
    gradB=AA.T@transformed
    return value,np.concatenate([gradA.ravel(),gradB.ravel()])
scale=raw(theta0)[0]
def objective(theta):
    value,grad=raw(theta)
    return value/scale,grad/scale
direction=rng.normal(size=theta0.shape)
direction/=np.linalg.norm(direction)
eps=1e-5
num=(objective(theta0+eps*direction)[0]-objective(theta0-eps*direction)[0])/(2*eps)
ana=float(objective(theta0)[1]@direction)
print("factor-gradient check",num,ana)
result=minimize(objective,theta0,jac=True,method="L-BFGS-B",
                options=dict(maxiter=700,maxcor=30,ftol=1e-12,gtol=1e-7,maxls=40))
AA,BB=unpack(result.x)
U=Ri@AA; V=BB@Si
np.savez("/work/geometry_joint.npz",U=U.astype(np.float64),V=V.astype(np.float64))
np.savez("/work/joint_metric.npz",Sigma=Sigma,R=R,GA=GA,GHii=GHii,GHij=GHij,crows=crows,mean=m)
print("initial/final quadratic weight objective",scale,raw(result.x)[0])
print("iterations",result.nit,"status",result.message)
print("factor maximum",max(abs(U).max(),abs(V).max()))
for name in ["cov05_balanced","cov20_balanced","spatial_balanced","geometry_spatial","geometry_cov20","geometry_cov50","geometry_joint"]:
    f=np.load("/work/"+name+".npz")
    E=f["U"]@f["V"]-W0
    print(name,"joint quadratic objective",float(np.sum(E*quadratic_operator(E))))
