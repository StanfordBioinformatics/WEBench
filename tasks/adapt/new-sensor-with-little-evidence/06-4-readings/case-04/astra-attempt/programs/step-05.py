# WHY: Integrate a bounded sensor-calibration model using only supplied means and covariances, not network behavior.
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss

s=np.load("/work/source.npz")
e=np.load("/work/evidence.npz")
X=e["deploy_x"]; C=e["C"]; planes=e["planes"].astype(int)
n=len(X); mean=X.mean(0); scatter=(X-mean).T@(X-mean)

angles=np.linspace(-4*np.pi/9,4*np.pi/9,401)
logs=np.linspace(-.4,.4,81)
tt,ll=np.meshgrid(angles,logs,indexing="ij")
t=tt.ravel(); l=ll.ravel(); g=np.exp(l)
co=np.cos(t); si=np.sin(t)
A=np.zeros((len(t),2,2))
A[:,0,0]=g*co; A[:,0,1]=-g*si
A[:,1,0]=g*si; A[:,1,1]=g*co
edge=np.ones(tt.shape)
edge[[0,-1],:]*=.5; edge[:,[0,-1]]*=.5
node,weight=leggauss(80)
b0=1.5*node
bw=1.5*weight
pdf=lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)
grids={"theta":t,"loggain":l}
np.set_printoptions(precision=4,suppress=True)

for k,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]
    tb=scatter[np.ix_(ij,ij)]
    am=A@s["mu"][ij]
    v=(A@cb@A.transpose(0,2,1))/n
    center=mean[ij]-am
    sig0=np.sqrt(v[:,0,0])
    slope=v[:,1,0]/v[:,0,0]
    sig1=np.sqrt(v[:,1,1]-v[:,1,0]**2/v[:,0,0])
    cm=center[:,1,None]+slope[:,None]*(b0[None,:]-center[:,0,None])
    lo=(-1.5-cm)/sig1[:,None]
    hi=(1.5-cm)/sig1[:,None]
    z=np.maximum(ndtr(hi)-ndtr(lo),1e-300)
    f0=pdf((b0[None,:]-center[:,0,None])/sig0[:,None])/sig0[:,None]
    integrand=f0*bw
    Z=np.sum(integrand*z,axis=1)
    dphi=pdf(lo)-pdf(hi)
    first1=cm*z+sig1[:,None]*dphi
    bm=np.stack([np.sum(integrand*z*b0,axis=1),np.sum(integrand*first1,axis=1)],axis=1)/Z[:,None]
    invsigma=np.linalg.inv(v*n)
    loglik=-(n-1)/2*np.linalg.slogdet(v*n)[1]-.5*np.einsum("nij,ji->n",invsigma,tb)+np.log(Z)
    logq=loglik+np.log(edge.ravel())
    q=np.exp(logq-logsumexp(logq))
    grids[f"q{k}"]=q
    grids[f"beta_mean{k}"]=bm
    def interval(a):
        order=np.argsort(a); cs=np.cumsum(q[order])
        return np.interp([.05,.5,.95],cs,a[order])
    print("plane",k,
          "theta mean/5,50,95 deg",round(np.rad2deg(q@t),2),np.rad2deg(interval(t)),
          "gain mean/5,50,95",round(q@g,4),interval(g),
          "beta mean",q@bm,
          "target mean",q@(am+bm))
np.savez("/work/calibration_grids.npz",**grids)
np.savez("/work/data_moments.npz",mean=mean,scatter=scatter,n=n)
