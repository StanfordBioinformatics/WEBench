# WHY: Compare analytic spectral metrics using only conv1 coefficient quadratic
# forms and conv2 channel norms. No inputs, activations, logits, or labels are used.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
w=S["conv1_w"].reshape(32,3,15)
d2=np.sum(S["conv2_w"]**2,axis=(0,2,3))
N=256
om=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(om,om,indexing="ij")
rr=xx*xx+yy*yy
coords=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
delta=coords[:,None,:]-coords[None,:,:]
# Rotation: one common-colour axis and two colour-opponent axes.
U=np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
U/=np.linalg.norm(U,axis=1)[:,None]
wr=np.einsum("ac,oci->oai",U,w)
def metric(alpha,blur):
    power=(rr+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur*blur*rr)
    cov=np.fft.ifft2(power).real
    cov/=cov[0,0]
    return cov[delta[:,:,0]%N,delta[:,:,1]%N]
results=[]
for alpha in np.arange(1.5,3.51,.25):
    for blur in (0.,.2,.35,.5,.65,.8):
        C=metric(alpha,blur)
        E=np.einsum("oci,ij,odj->ocd",wr,C,wr)
        # Positive colour metric in a fixed luminance/opponent basis.
        def fun(t):
            vals=np.exp(t)
            q=np.einsum("oi,i->o",np.diagonal(E,axis1=1,axis2=2),vals)
            return np.log(q/d2)
        res=least_squares(fun,np.log([2.8,.1,.05]),max_nfev=100)
        vals=np.exp(res.x)
        R=U.T@np.diag(vals)@U
        corr=R/np.sqrt(np.outer(np.diag(R),np.diag(R)))
        results.append((float(np.mean(res.fun**2)),alpha,blur,vals,R,corr))
results.sort(key=lambda x:x[0])
for loss,alpha,blur,vals,R,corr in results[:15]:
    print("log-RMS",round(np.sqrt(loss),4),"alpha",alpha,"blur",blur,
          "colour eigenvalues",np.round(vals,4),
          "RGB correlations",np.round(corr[np.triu_indices(3,1)],4))
# Show how much the preferred metrics differ as spatial redistribution rules.
keep=np.flatnonzero(np.abs(coords[:,1])<=1)
for loss,alpha,blur,vals,R,corr in results[:5]:
    C=metric(alpha,blur)
    T=np.linalg.solve(C[np.ix_(keep,keep)],C[keep,:]).T
    print("alpha",alpha,"blur",blur,"top-left exterior coefficient map:\n",
          np.round(T[0].reshape(3,3),3))
np.savez("/work/metric_diagnostics.npz",
         table=np.array([[r[0],r[1],r[2],*r[3]] for r in results]))
