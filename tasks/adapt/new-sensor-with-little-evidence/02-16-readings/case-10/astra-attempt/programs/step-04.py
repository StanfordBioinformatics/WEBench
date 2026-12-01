# WHY: Estimate bounded sensor parameters from the stated affine equations and supplied mean/covariance, never from network behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load('/work/source_arrays.npz')
M=np.load('/work/moments.npz')
code = r'''
import numpy as np
D=np.load('/work/source_arrays.npz')
M=np.load('/work/moments.npz')
C,S,m=M['C'],M['S'],M['m']
mu=D['mu']; K=D['P'].T@D['P']; planes=D['planes'].astype(int)
n=len(D['deploy_x'])
limit=4*np.pi/9
lo=np.r_[np.full(6,-limit),np.full(6,-.4),np.full(12,-1.5)]
hi=-lo
J=np.array([[0.,-1.],[1.,0.]])
def matrices(q):
    A=np.zeros((12,12)); B=np.zeros((12,12))
    for b,ij in enumerate(planes):
        t=q[b]; g=np.exp(q[6+b])
        R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)]=g*R
        B[np.ix_(ij,ij)]=R.T/g
    return A,B
def objective(q,grad=True):
    A,B=matrices(q)
    v=m-q[12:]
    u=B@v-mu
    f=n*(2*np.sum(q[6:12])+.5*np.sum((K@B@S)*B)+.5*u@K@u)
    if not grad:
        return f
    G=n*(K@B@S+np.outer(K@u,v))
    der=np.zeros(24)
    for b,ij in enumerate(planes):
        Bb=B[np.ix_(ij,ij)]
        Gb=G[np.ix_(ij,ij)]
        der[b]=np.sum(Gb*(-J@Bb))
        der[6+b]=2*n-np.sum(Gb*Bb)
    der[12:]=-n*B.T@K@u
    return f,der
'''
open('/work/sensor_model.py','w').write(code)
import sys
sys.path.insert(0,'/work')
from sensor_model import *
q=np.zeros(24)
for b,ij in enumerate(planes):
    cc=C[np.ix_(ij,ij)]; ss=S[np.ix_(ij,ij)]
    _,vc=np.linalg.eigh(cc); _,vs=np.linalg.eigh(ss)
    ac=np.arctan2(vc[1,-1],vc[0,-1])
    ass=np.arctan2(vs[1,-1],vs[0,-1])
    q[b]=np.clip((ass-ac+np.pi/2)%np.pi-np.pi/2,-limit,limit)
    R=np.array([[np.cos(q[b]),-np.sin(q[b])],[np.sin(q[b]),np.cos(q[b])]])
    q[6+b]=np.clip(.5*np.log(np.trace(np.linalg.solve(R@cc@R.T,ss))/2),-.4,.4)
A,B=matrices(q)
q[12:]=np.clip(m-A@mu,-1.5,1.5)
rng=np.random.default_rng(4102)
results=[]
for r in range(20):
    start=q.copy() if r==0 else np.clip(q+rng.normal(size=24)*np.r_[np.full(6,.35),np.full(6,.15),np.full(12,.25)],lo,hi)
    opt=minimize(objective,start,jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi)),
                 options={'maxiter':1500,'ftol':1e-13,'gtol':1e-8})
    results.append(opt)
best=min(results,key=lambda z:z.fun)
q=best.x
eps=1e-5
H=np.column_stack([(objective(q+eps*np.eye(24)[i])[1]-objective(q-eps*np.eye(24)[i])[1])/(2*eps) for i in range(24)])
H=(H+H.T)/2
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("objective minima",np.round(sorted(r.fun for r in results),6))
print("angles degrees",q[:6]*180/np.pi)
print("gains",np.exp(q[6:12]))
print("beta",q[12:])
print("gradient",best.jac)
print("Hessian eigenvalues",np.linalg.eigvalsh(H))
print("local unconstrained standard errors",np.sqrt(np.diag(np.linalg.inv(H))))
np.savez('/work/moment_map.npz',q=q,H=H,objective=best.fun)
