# WHY: Analyze normalization and DC constraints using supplied weight tensors only.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
G=np.load("/work/kernel_geometry.npz")
w=D["conv1_w"].reshape(32,3,15)
coords=G["coords"]; idx=G["indices"]; imp=G["importance"]
dc=G["dc"]
N=256
f=2*np.pi*np.fft.fftfreq(N)
lam=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
delta=coords[:,None,:]-coords[None,:,:]
def metric(p,blur=0.25,cutoff=0.12):
    ac=np.fft.ifft2((cutoff**2+lam)**(-p)*np.exp(-blur*lam)).real
    ac/=ac[0,0]
    return ac[delta[:,:,0]%N,delta[:,:,1]%N]
print("Exponent, color corr, norm CV, norm/downstream CV")
for p in (1.25,1.4,1.5,1.6,1.75,2.0):
    C=metric(p)
    for rho in (.85,.9,.95):
        Q=rho*np.ones((3,3))+(1-rho)*np.eye(3)
        norm=np.sqrt(np.einsum("ocp,cd,pq,odq->o",w,Q,C,w))
        print(p,rho,round(norm.std()/norm.mean(),4),round((norm/imp).std()/(norm/imp).mean(),4))
# Weight/bias least squares: coefficient offsets, not inferred activations.
A=np.column_stack([-dc,np.ones(32)])
theta=np.linalg.lstsq(A,D["conv1_b"],rcond=None)[0]
resid=D["conv1_b"]-A@theta
print("Bias/DC coefficient relation (RGB offsets, intercept):",theta)
print("Residuals:",np.round(resid,3))

C=metric(1.6)
T=C[np.ix_(idx,idx)]
M=np.linalg.solve(T,C[idx,:]).T
base=np.linalg.solve(T,np.ones(3))
base/=base.sum()
Mdc=M+np.outer(1-M.sum(1),base)
u=w@Mdc
Q=.9*np.ones((3,3))+.1*np.eye(3)
E=lambda a,C: np.einsum("ocp,cd,pq,odq->o",a,Q,C,a)
e0=E(w,C); et=E(u,T)
qbase=dc[:,:,None]*base
detail=u-qbase
eb=E(qbase,T); ed=E(detail,T)
gain=np.sqrt(np.maximum(e0-eb,0)/np.maximum(ed,1e-20))
print("DC-preserving spatial projection:\n",np.round(Mdc,3))
print("minimum-energy DC basis:",base)
print("source norm / target norm / DC-only norm / detail gain")
for o in range(32):
    print(o,*np.round([e0[o]**.5,et[o]**.5,eb[o]**.5,gain[o]],3))
np.savez("/work/metric_inspection.npz",C=C,T=T,M=M,Mdc=Mdc,Q=Q,base=base,gain=gain,dc_target=u)
