# WHY: Estimate a compact analytic spectral metric from folded weight norms only.
# The objective compares quadratic weight norms with outgoing weight norms.
# No inputs, outputs, or activations are computed or fitted.
import numpy as np
from scipy.optimize import least_squares

w=np.asarray(W["conv1_w"],dtype=np.float64).reshape(32,3,15)
w2=np.asarray(W["conv2_w"],dtype=np.float64)
basis=np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
basis/=np.linalg.norm(basis,axis=1,keepdims=True)
v=np.einsum("mc,ocj->omj",basis,w)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]
centres=2*np.arange(32)
validy=(centres[:,None]+coords[None,:,0]>=0)&(centres[:,None]+coords[None,:,0]<64)
validx=(centres[:,None]+coords[None,:,1]>=0)&(centres[:,None]+coords[None,:,1]<64)
mask=(validy.astype(float).T@validy/32)*(validx.astype(float).T@validx/32)

N=128
f=2*np.pi*np.fft.fftfreq(N)
ky,kx=np.meshgrid(f,f,indexing="ij")
lap=4*np.sin(ky/2)**2+4*np.sin(kx/2)**2
rad2=ky*ky+kx*kx
def spatial(alpha,blur,k0):
    ps=(k0*k0+lap)**(-alpha/2)*np.exp(-blur*blur*rad2)
    cv=np.fft.ifft2(ps).real
    cv/=cv[0,0]
    return cv[dy%N,dx%N]*mask,cv
def metric(params,k0):
    alpha,blur,lr,lg,corr,scale=params
    rb,gg=np.exp(lr),np.exp(lg)
    cross=corr*np.sqrt(rb*gg)
    kl,_=spatial(alpha,blur,k0)
    kc,_=spatial(alpha+.4,blur+.15,k0)
    ql=np.einsum("oi,ij,oj->o",v[:,0],kl,v[:,0])
    qr=np.einsum("oi,ij,oj->o",v[:,1],kc,v[:,1])
    qg=np.einsum("oi,ij,oj->o",v[:,2],kc,v[:,2])
    qrg=np.einsum("oi,ij,oj->o",v[:,1],kc,v[:,2])
    return (3-rb-gg)*ql+rb*qr+gg*qg+2*cross*qrg
targets={
    "folded":np.sqrt(np.sum(w2*w2,axis=(0,2,3))),
    "row_normalized":np.sqrt(np.sum((w2/np.linalg.norm(w2.reshape(64,-1),axis=1)[:,None,None,None])**2,axis=(0,2,3)))
}
results={}
np.set_printoptions(precision=5,suppress=True,linewidth=150)
for name,target in targets.items():
    target=target/np.exp(np.mean(np.log(target)))
    for k0 in [.06,.10,.16]:
        def residual(p):
            return .5*np.log(metric(p,k0))-np.log(target)-p[-1]
        p0=[2.7,.4,np.log(.12),np.log(.03),0.,0.]
        lo=[2.,.15,np.log(.01),np.log(.002),-.8,-2.]
        hi=[3.6,.85,np.log(.5),np.log(.25),.8,2.]
        fit=least_squares(residual,p0,bounds=(lo,hi),max_nfev=180,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        p=fit.x
        results[name+"_"+str(k0)]=p
        print(name,"k0",k0,"lognorm RMS",np.sqrt(np.mean(fit.fun**2)))
        print(" alpha, blur, RB variance, green variance, chroma correlation, logscale:",
              [p[0],p[1],np.exp(p[2]),np.exp(p[3]),p[4],p[5]])
        _,cv=spatial(p[0],p[1],k0)
        print(" luma spatial correlations:",cv[0,[1,2,3,4]])
        print(" norm residuals:",fit.fun)
np.savez("/work/spectral_metric_estimates.npz",**results)
