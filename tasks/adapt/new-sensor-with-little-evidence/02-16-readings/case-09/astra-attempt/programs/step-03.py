# WHY: Estimate the sensor's affine parameters from mean/covariance evidence under a stated Gaussian moment approximation.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source.npz"); M=np.load("/work/moments.npz")
C=M["C"]; S=M["S"]; m=M["m"]; mu=D["mu"]
pairs=D["planes"].astype(int); Q=np.linalg.inv(C); n=len(D["deploy_x"])
angle_bound=4*np.pi/9
bounds=[(-angle_bound,angle_bound)]*6+[(-.4,.4)]*6+[(-1.5,1.5)]*12

def matrices(p):
    T=np.zeros((12,12)); dT=np.zeros((12,12))
    for b,ij in enumerate(pairs):
        c=np.cos(p[b]); s=np.sin(p[b]); r=np.exp(-p[6+b])
        T[np.ix_(ij,ij)]=r*np.array([[c,s],[-s,c]])
        dT[np.ix_(ij,ij)]=r*np.array([[-s,c],[-c,-s]])
    return T,dT

def objective(p):
    T,dT=matrices(p); v=m-p[12:]; r=T@v-mu
    H=Q@T@S
    val=2*n*p[6:12].sum()+.5*(n-1)*np.sum(H*T)+.5*n*r@Q@r
    G=(n-1)*H+n*np.outer(Q@r,v)
    grad=np.empty(24)
    for b,ij in enumerate(pairs):
        grad[b]=np.sum(G[np.ix_(ij,ij)]*dT[np.ix_(ij,ij)])
        grad[6+b]=2*n-np.sum(G[np.ix_(ij,ij)]*T[np.ix_(ij,ij)])
    grad[12:]=-n*T.T@Q@r
    return val,grad

p0=np.zeros(24)
for b,ij in enumerate(pairs):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    ec,vc=np.linalg.eigh(cb); es,vs=np.linalg.eigh(sb)
    a=(np.arctan2(vs[1,-1],vs[0,-1])-np.arctan2(vc[1,-1],vc[0,-1])+np.pi/2)%np.pi-np.pi/2
    p0[b]=np.clip(a,-angle_bound,angle_bound)
    p0[6+b]=np.clip(.5*np.log(.5*np.sum(es/ec)),-.4,.4)
T,_=matrices(p0)
p0[12:]=np.clip(m-np.linalg.solve(T,mu),-1.5,1.5)
rng=np.random.default_rng(402)
results=[]
for k in range(16):
    p=p0.copy()
    if k:
        p[:6]=np.clip(p[:6]+rng.normal(0,.6,6),-angle_bound,angle_bound)
        p[6:12]=rng.uniform(-.4,.4,6)
        p[12:]=rng.uniform(-1.5,1.5,12)
    res=minimize(objective,p,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1500,"ftol":1e-13,"gtol":1e-7})
    results.append(res)
best=min(results,key=lambda r:r.fun)
p=best.x
print("objective values:",[round(r.fun,6) for r in results])
print("angles (radians):",p[:6])
print("gains:",np.exp(p[6:12]))
print("offsets:",p[12:])
print("gradient norm (unconstrained):",np.linalg.norm(best.jac))
print("success:",best.success,best.message)
np.savez("/work/moment_map.npz",parameters=p,objective=best.fun)
# Save reusable moment-only routines for uncertainty calculations.
from pathlib import Path
Path("/work/moment_model.py").write_text('''import numpy as np
D=np.load("/work/source.npz"); M=np.load("/work/moments.npz")
C=M["C"]; S=M["S"]; m=M["m"]; mu=D["mu"]
pairs=D["planes"].astype(int); Q=np.linalg.inv(C); n=len(D["deploy_x"])
bound=4*np.pi/9
lo=np.r_[np.full(6,-bound),np.full(6,-.4),np.full(12,-1.5)]
hi=-lo
def calc(p, grad=True):
    p=np.atleast_2d(p); N=len(p)
    T=np.zeros((N,12,12)); dT=np.zeros_like(T)
    c=np.cos(p[:,:6])*np.exp(-p[:,6:12])
    s=np.sin(p[:,:6])*np.exp(-p[:,6:12])
    for b,(i,j) in enumerate(pairs):
        T[:,i,i]=T[:,j,j]=c[:,b]
        T[:,i,j]=s[:,b]; T[:,j,i]=-s[:,b]
        dT[:,i,i]=dT[:,j,j]=-s[:,b]
        dT[:,i,j]=c[:,b]; dT[:,j,i]=-c[:,b]
    v=m-p[:,12:]
    r=np.einsum("nij,nj->ni",T,v)-mu
    qr=r@Q
    H=Q@T@S
    val=2*n*p[:,6:12].sum(axis=1)+.5*(n-1)*np.sum(H*T,axis=(1,2))+.5*n*np.sum(r*qr,axis=1)
    if not grad: return val
    G=(n-1)*H+n*qr[:,:,None]*v[:,None,:]
    g=np.empty_like(p)
    for b,ij in enumerate(pairs):
        gg=G[:,ij[:,None],ij]; tt=T[:,ij[:,None],ij]; dt=dT[:,ij[:,None],ij]
        g[:,b]=np.sum(gg*dt,axis=(1,2))
        g[:,6+b]=2*n-np.sum(gg*tt,axis=(1,2))
    g[:,12:]=-n*np.einsum("nji,nj->ni",T,qr)
    return val,g
''')
