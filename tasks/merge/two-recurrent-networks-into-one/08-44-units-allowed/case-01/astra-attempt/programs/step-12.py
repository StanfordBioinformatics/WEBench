# WHY: Define and gradient-check a weight-only Lyapunov model-reduction objective. No EXECUTE arrays or network evaluations are used.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
from pathlib import Path
code = r'''
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
S=np.load("/work/shared16.npz")
Q=np.load("/work/reduction12.npz")
Rlag=np.load("/work/input_statistics.npz")["R"]
f=S["F"]; g=S["G"]/.01; b=S["d"]/.01; c=S["C"]*.01
weights=np.tile(np.r_[np.full(16,.25),np.full(16,.5),np.ones(16),np.full(4,4.)],2)
W=(weights[:,None]*c).T@(weights[:,None]*c)
norm=np.trace(W)
W=W/norm
n=16; r=12; N=n+r
def cov(A,B):
    fs=[B]
    force=B@Rlag[0]@B.T
    for k in range(1,len(Rlag)):
        fs.append(A@fs[-1])
        cross=fs[-1]@Rlag[k]@B.T
        force+=cross+cross.T
    P=solve_discrete_lyapunov(A,force,method="bilinear")
    return (P+P.T)/2,fs
def pack(a,B,d,H):
    return np.r_[a.ravel(),B.ravel(),d.ravel(),H.ravel()]
def unpack(x):
    a=x[:144].reshape(12,12)
    B=x[144:240].reshape(12,8)
    d=x[240:252]
    H=x[252:].reshape(16,12)
    return a,B,d,H
def initial():
    T=Q["T"]; J=Q["J"]
    a=J@S["F"]@T; B=J@S["G"]; d=J@S["d"]; H=T/.01
    P,_=cov(a,B); m=np.linalg.solve(np.eye(r)-a,d)
    scale=np.sqrt(np.maximum(np.diag(P)+m*m,1e-12))
    a=a/scale[:,None]*scale[None,:]
    B=B/scale[:,None]; d=d/scale; H=H*scale[None,:]
    return pack(a,B,d,H)
def objective(x,gradient=True):
    a,B,d,H=unpack(x)
    rho=np.max(np.abs(np.linalg.eigvals(a)))
    if rho>=.997:
        # A stability guard, based only on the reduced transition matrix.
        ev,vl=np.linalg.eig(a)
        k=np.argmax(np.abs(ev)); lam=ev[k]
        inv=np.linalg.inv(vl)
        gr=np.real((np.conj(lam)/abs(lam))*np.outer(inv[k,:],vl[:,k]))
        value=1e3+1e5*(rho-.997)**2
        grad=pack(2e5*(rho-.997)*gr,np.zeros_like(B),np.zeros_like(d),np.zeros_like(H))
        return (value,grad) if gradient else value
    A=block_diag(f,a); G=np.vstack([g,B])
    E=np.column_stack([np.eye(n),-H])
    Q0=E.T@W@E
    P,fs=cov(A,G)
    Qobs=solve_discrete_lyapunov(A.T,Q0,method="bilinear")
    Qobs=(Qobs+Qobs.T)/2
    value=np.sum(Q0*P)
    gradA=2*Qobs@A@P
    gradG=2*Qobs@G@Rlag[0]
    acc=np.zeros_like(G)
    for k in range(len(Rlag)-1,0,-1):
        acc+=2*Qobs@G@Rlag[k]
        gradG+=2*Qobs@fs[k]@Rlag[k]
        gradA+=acc@fs[k-1].T
        acc=A.T@acc
    gradG+=acc
    gradE=2*W@E@P

    # Analytic mean and startup terms. Infinite sums have negligible tails after T=256.
    duration=256.
    M=np.eye(N)-A
    m=np.linalg.solve(M,np.r_[b,d])
    u=np.linalg.solve(M,m); q=u-m
    err=E@m; errq=E@q
    Pinit=solve_discrete_lyapunov(A,np.outer(m,m),method="bilinear")
    Pinit=(Pinit+Pinit.T)/2
    alpha=1-1/duration; beta=-2/duration; gamma=1/duration
    value+=alpha*(err@W@err)+beta*(err@W@errq)+gamma*np.sum(Q0*Pinit)
    gradE+=2*alpha*np.outer(W@err,m)
    gradm=2*alpha*E.T@W@err
    gradE+=beta*(np.outer(W@errq,m)+np.outer(W@err,q))
    gradm+=beta*E.T@W@errq
    gradq=beta*E.T@W@err
    gradu=gradq; gradm-=gradq
    adj=np.linalg.solve(M.T,gradu)
    gradA+=np.outer(adj,u); gradm+=adj
    gradA+=2*gamma*Qobs@A@Pinit
    gradm+=2*gamma*Qobs@m
    gradE+=2*gamma*W@E@Pinit
    adj=np.linalg.solve(M.T,gradm)
    gradA+=np.outer(adj,m)
    grada=gradA[n:,n:]
    gradB=gradG[n:]
    gradd=adj[n:]
    gradH=-gradE[:,n:]
    grad=pack(grada,gradB,gradd,gradH)
    return (float(value),grad) if gradient else float(value)
'''
Path("/work/weight_reduction.py").write_text(code)
exec(code)
x=initial()
value,grad=objective(x)
print("initial matrix objective",value,"gradient norm",np.linalg.norm(grad))
rng=np.random.default_rng(321)
for _ in range(8):
    v=rng.normal(size=x.size); v/=np.linalg.norm(v)
    eps=1e-6
    fd=(objective(x+eps*v,False)-objective(x-eps*v,False))/(2*eps)
    an=grad@v
    print("directional derivative",fd,an,"relative difference",abs(fd-an)/max(1e-8,abs(fd),abs(an)))
np.save("/work/reduction_initial.npy",x)
