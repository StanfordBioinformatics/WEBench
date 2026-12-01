# WHY: Estimate the bounded affine sensor transform from supplied mean/covariance and source whitening statistics.
import numpy as np
from scipy.optimize import minimize
from pathlib import Path
D = np.load("/work/source_arrays.npz")
T = np.load("/work/summaries.npz")
C, S, m = T["C"], T["S"], T["m"]
mu, P = D["mu"], D["P"]
pairs = D["planes"].astype(int)
H = P.T @ P
n = 8
limit = 4*np.pi/9
bounds = [(-limit,limit)]*6+[(-.4,.4)]*6+[(-1.5,1.5)]*12
J = np.array([[0.,-1.],[1.,0.]])

def matrices(q):
    A = np.zeros((12,12))
    B = np.zeros((12,12))
    for b,ij in enumerate(pairs):
        t,l=q[b],q[6+b]
        R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)]=np.exp(l)*R
        B[np.ix_(ij,ij)]=np.exp(-l)*R.T
    return A,B

def objective(q, grad=True):
    A,B=matrices(q)
    v=m-q[12:]
    r=B@v-mu
    E=B@S@B.T
    f=2*n*q[6:12].sum()+n/2*(np.sum(H*E)+r@H@r)
    if not grad:
        return f
    Hr=H@r
    K=n*(H@B@S+np.outer(Hr,v))
    g=np.zeros(24)
    for b,ij in enumerate(pairs):
        bb=B[np.ix_(ij,ij)]
        kk=K[np.ix_(ij,ij)]
        g[b]=np.sum(kk*(-J@bb))
        g[6+b]=2*n-np.sum(kk*bb)
    g[12:]=-n*B.T@Hr
    return f,g

angles=np.clip(np.load("/work/pairangles.npy"),-limit,limit)
q0=np.r_[angles,np.zeros(6),np.zeros(12)]
A,_=matrices(q0)
q0[12:]=np.clip(m-A@mu,-1.5,1.5)
rng=np.random.default_rng(725)
starts=[q0,np.zeros(24)]
for k in range(28):
    q=q0.copy()
    if k<16:
        q[:6]=np.clip(q[:6]+rng.normal(0,.5,6),-limit,limit)
    else:
        q[:6]=rng.uniform(-limit,limit,6)
    q[6:12]=rng.uniform(-.4,.4,6)
    q[12:]=rng.uniform(-1.5,1.5,12)
    starts.append(q)
solutions=[]
for q in starts:
    opt=minimize(objective,q,jac=True,bounds=bounds,method="L-BFGS-B",
                 options={"maxiter":1500,"ftol":1e-12,"gtol":1e-7})
    solutions.append(opt)
solutions.sort(key=lambda r:r.fun)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for o in solutions[:5]:
    print("nll",o.fun,"converged",o.success,
          "theta(deg)",o.x[:6]*180/np.pi,"gain",np.exp(o.x[6:12]),
          "beta",o.x[12:])
q=solutions[0].x
A,B=matrices(q)
print("inferred population new-sensor mean", A@mu+q[12:])
print("mean residual",m-A@mu-q[12:])
np.savez("/work/moment_mle.npz",q=q,A=A,B=B,nll=solutions[0].fun)
names=["mu","P","W1","b1","W2","b2","W3","b3"]
out={k:D[k].copy() for k in names}
out["mu"]=A@mu+q[12:]
out["P"]=P@B
np.savez("/work/mle_candidate.npz",**out)
# Preserve the statistics-based likelihood definition for posterior integration.
Path("/work/calibration_model.py").write_text(
'''import numpy as np
D=np.load("/work/source_arrays.npz")
T=np.load("/work/summaries.npz")
C,S,m,mu,P=T["C"],T["S"],T["m"],D["mu"],D["P"]
pairs=D["planes"].astype(int)
H=P.T@P
n=8
limit=4*np.pi/9
lo=np.r_[np.full(6,-limit),np.full(6,-.4),np.full(12,-1.5)]
hi=-lo
J=np.array([[0.,-1.],[1.,0.]])
def matrices(q):
    A=np.zeros((12,12)); B=np.zeros((12,12))
    for b,ij in enumerate(pairs):
        t,l=q[b],q[6+b]
        R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)]=np.exp(l)*R
        B[np.ix_(ij,ij)]=np.exp(-l)*R.T
    return A,B
def objective(q,grad=True):
    A,B=matrices(q)
    v=m-q[12:]
    r=B@v-mu
    E=B@S@B.T
    f=2*n*q[6:12].sum()+n/2*(np.sum(H*E)+r@H@r)
    if not grad: return f
    Hr=H@r
    K=n*(H@B@S+np.outer(Hr,v))
    g=np.zeros(24)
    for b,ij in enumerate(pairs):
        bb=B[np.ix_(ij,ij)]; kk=K[np.ix_(ij,ij)]
        g[b]=np.sum(kk*(-J@bb))
        g[6+b]=2*n-np.sum(kk*bb)
    g[12:]=-n*B.T@Hr
    return f,g
''')
