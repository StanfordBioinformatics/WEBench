# WHY: Select a coefficient metric from source-weight norm dispersion, then form camera-compensation operators.
# The objective uses source weights only; there are no examples, outputs, or activation targets.
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import convolve1d
z=np.load("/work/source_arrays.npz")
N=64; pos=np.arange(0,N,2)
C=convolve1d(np.eye(N),z["cam_blur"],axis=0,mode="mirror")
def shifts(offsets):
    A=np.zeros((len(offsets),32,N))
    for t,offset in enumerate(offsets):
        j=pos+offset
        ok=(j>=0)&(j<N)
        A[t,np.where(ok)[0],j[ok]]=1
    return A
Ah=shifts(np.arange(-1,2)); Aw=shifts(np.arange(-2,3))
Bh=Ah@C; Bw=Aw@C
d=np.arange(N)[:,None]-np.arange(N)[None,:]
scales=np.array([.5,1,2,4,8,16,32.])
g=[]; h=[]; o=[]
for ell in scales:
    R=np.exp(-.5*(d/ell)**2)
    def gram(A,B):
        return np.einsum("api,ij,bpj->ab",A,R,B,optimize=True)/32
    g.append(np.kron(gram(Bh,Bh),gram(Bw,Bw)))
    h.append(np.kron(gram(Bh,Ah),gram(Bw,Aw)))
    o.append(np.kron(gram(Ah,Ah),gram(Aw,Aw)))
g,h,o=map(np.stack,[g,h,o])
w=z["conv1_w"].reshape(32,3,15)
Eind=np.einsum("icp,spq,icq->is",w,o,w,optimize=True)
lum=w.sum(axis=1)
Elum=np.einsum("ip,spq,iq->is",lum,o,lum,optimize=True)
def objective(theta):
    alpha,rho=theta
    weights=scales**alpha
    e=((1-rho)*Eind+rho*Elum)@weights/weights.sum()
    return np.var(np.log(e))
fit=minimize(objective,[.5,.97],bounds=[(0,1),(.8,.999)],
             method="L-BFGS-B",options={"ftol":1e-14,"gtol":1e-10})
alpha,rho=fit.x
weights=scales**alpha; weights*=7/weights.sum()
G=np.einsum("s,sij->ij",weights,g)
H=np.einsum("s,sij->ij",weights,h)
O=np.einsum("s,sij->ij",weights,o)
color=rho*np.ones((3,3))+(1-rho)*np.eye(3)
def inner(a,M,b):
    return np.einsum("icp,pq,idq,cd->i",a,M,b,color,optimize=True)
source=inner(w,O,w)
print("Weight-derived scale exponent:",alpha,"RGB correlation:",rho)
print("Log-energy standard deviation:",np.sqrt(fit.fun))
print("Scale weights:",weights)
print("Source kernel energies:",source/7)
lam=7e-4
for mode,L in [("none",None),("DC",np.ones((1,15))),
               ("constant boundaries",np.array([
                   np.outer(a,b).ravel()
                   for a in [np.ones(3),np.array([0,1,1])]
                   for b in [np.ones(5),np.array([0,0,1,1,1]),np.array([1,1,1,1,0])]
               ]))]:
    A=G+lam*np.eye(15)
    T=np.linalg.solve(A,H+lam*np.eye(15))
    if L is not None:
        D=np.linalg.solve(A,L.T)
        T+=D@np.linalg.solve(L@D,L-L@T)
    wp=w@T.T
    power=inner(wp,G,wp)
    error=power-2*inner(wp,H,w)+source
    print(mode,"relative error",error.sum()/source.sum(),"norm ratio",
          np.linalg.norm(wp)/np.linalg.norm(w),"energy ratio",
          np.min(power/source),np.median(power/source),np.max(power/source))
np.savez("/work/refined_metrics.npz",G=G,H=H,O=O,color=color,
         alpha=alpha,rho=rho,scale_weights=weights,scales=scales,ridge=lam,
         G_scales=g,H_scales=h,O_scales=o)
