# WHY: Construct a compact inverse-camera transformation by matching linear convolution-weight operators.
# The multiscale metric is an analytic 1/f^2-like spatial metric, not a statistic fitted to images.
import numpy as np
from scipy.linalg import solve
d = np.load("/work/source_weights.npz")
b = d["cam_blur"]
N = 64
B = np.zeros((N,N))
for i in range(N):
    for t,bt in zip(range(-5,6),b):
        j = i+t
        if j < 0: j = -j
        if j >= N: j = 2*N-2-j
        B[i,j] += bt
def selections(offsets, n=N, stride=2):
    p=np.arange(0,n,stride)
    mats=[]
    for off in offsets:
        E=np.zeros((len(p),n))
        q=p+off
        valid=(q>=0)&(q<n)
        E[np.where(valid)[0],q[valid]]=1.
        mats.append(E)
    return np.array(mats)
Ey=selections(np.arange(-1,2))
Ex=selections(np.arange(-2,3))
delta=np.arange(N)[:,None]-np.arange(N)[None,:]
scales=2.**np.arange(-1,6.0001,.5)
weights=np.ones(len(scales))
weights[[0,-1]]=.5
weights/=weights.sum()
G=np.zeros((15,15)); T=G.copy(); U=G.copy()
def gram(E,A):
    return np.einsum("api,ij,bpj->ab",E,A,E,optimize=True)/E.shape[1]
for ell,weight in zip(scales,weights):
    C=np.exp(-.5*(delta/ell)**2)
    for M,A in [(G,B@C@B.T),(T,B@C),(U,C)]:
        M += weight*np.kron(gram(Ey,A),gram(Ex,A))
R=solve(G,T,assume_a="pos")
K=d["conv1_w"].reshape(-1,15)
Knew=K@R.T
ener0=np.einsum("ci,ij,cj->c",K,U,K).reshape(32,3).sum(1)
ener1=np.einsum("ci,ij,cj->c",Knew,G,Knew).reshape(32,3).sum(1)
cross=np.einsum("ci,ij,cj->c",Knew,T,K).reshape(32,3).sum(1)
err=ener0+ener1-2*cross
def errors(Kp):
    energy=np.einsum("ci,ij,cj->c",Kp,G,Kp).reshape(32,3).sum(1)
    cov=np.einsum("ci,ij,cj->c",Kp,T,K).reshape(32,3).sum(1)
    return np.sqrt(np.maximum(ener0+energy-2*cov,0)/ener0),np.sqrt(energy/ener0)
errbase,gainbase=errors(K)
errnew,gainnew=errors(Knew)
print("G condition:",np.linalg.cond(G))
print("operator weighted aggregate relative error before/after:",
      np.sqrt(np.sum(ener0*errbase**2)/ener0.sum()),
      np.sqrt(np.sum(err)/ener0.sum()))
print("new weight range:",Knew.min(),Knew.max(),"norm ratio:",np.linalg.norm(Knew)/np.linalg.norm(K))
print("channel: base error, corrected error, base norm ratio, corrected norm ratio")
for i in range(32):
    print(i,np.round([errbase[i],errnew[i],gainbase[i],gainnew[i]],4))
print("DC deviations per color: RMS/max",
      np.sqrt(np.mean((Knew.sum(1)-K.sum(1))**2)),
      np.max(np.abs(Knew.sum(1)-K.sum(1))))
print("inverse transformation for centered delta:")
print(np.round(R[:,7].reshape(3,5),4))
out={k:d[k].astype(np.float64) for k in d.files if k!="cam_blur"}
out["conv1_w"]=Knew.reshape(32,3,3,5)
np.savez("/work/direct_inverse.npz",**out)
np.savez("/work/operator_metric.npz",G=G,T=T,U=U,R=R,B=B,scales=scales,weights=weights)
