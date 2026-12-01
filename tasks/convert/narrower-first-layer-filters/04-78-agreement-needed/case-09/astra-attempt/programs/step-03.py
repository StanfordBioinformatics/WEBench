# WHY: Refine an analytic covariance model using only folded-kernel norms,
# and inspect the resulting kernel projection. No images or activations are used.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
w=z["conv1_w"].astype(float)
Q=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
v=np.einsum("ac,ocij->oaij",Q,w).reshape(32,3,15)
N=256
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fy*fy+fx*fx
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=coords[:,0,None]-coords[None,:,0]
dx=coords[:,1,None]-coords[None,:,1]
centres=2*np.arange(32)
validy=(centres[:,None]+coords[None,:,0]>=0)&(centres[:,None]+coords[None,:,0]<64)
validx=(centres[:,None]+coords[None,:,1]>=0)&(centres[:,None]+coords[None,:,1]<64)
pad=((validy.astype(float).T@validy)/32)*((validx.astype(float).T@validx)/32)
def spatial(alpha,blur,f0):
    ps=(r2+f0*f0)**(-alpha/2)*np.exp(-4*np.pi**2*blur**2*r2)
    cv=np.fft.ifft2(ps).real
    cv/=cv[0,0]
    return cv[dy%N,dx%N]
def assess(p,padding=1,mode="same",detail=False):
    a,s,lf,lr,lb=p[:5]
    R=spatial(a,s,np.exp(lf))
    R=R*((1-padding)+padding*pad)
    Rcs=[R,R,R]
    if mode=="smoothchroma":
        Rc=spatial(a+p[5],s,np.exp(lf))*((1-padding)+padding*pad)
        Rcs=[R,Rc,Rc]
    e=np.stack([np.einsum("oi,ij,oj->o",v[:,c],Rcs[c],v[:,c])
                for c in range(3)],axis=1)
    totals=e@np.array([1,np.exp(lr),np.exp(lb)])
    logs=np.log(totals)
    loss=np.mean((logs-logs.mean())**2)
    return (loss,totals,Rcs) if detail else loss
bounds=[(1.,3.8),(0.,0.9),(np.log(1/256),np.log(1/12)),
        (np.log(.002),np.log(.5)),(np.log(.002),np.log(.5))]
fits={}
for padding,mode in [(0,"same"),(1,"same"),(1,"smoothchroma")]:
    x0=[2.7,.5,np.log(1/100),np.log(.015),np.log(.04)]
    bds=bounds.copy()
    if mode=="smoothchroma":
        x0 += [.5]; bds += [(0,1.5)]
    fit=minimize(lambda p:assess(p,padding,mode),x0,method="L-BFGS-B",bounds=bds)
    loss,totals,Rcs=assess(fit.x,padding,mode,True)
    print("\npadding",padding,"mode",mode,"success",fit.success,"loss",loss)
    print("alpha,blur,f0,RG,YB[,chroma extra alpha]:",
          [*fit.x[:2],*np.exp(fit.x[2:5]),*fit.x[5:]])
    print("spectral energies:",np.round(totals,3))
    I=np.flatnonzero(np.abs(coords[:,1])<=1)
    R=Rcs[0]
    P=np.linalg.solve(R[np.ix_(I,I)],R[I,:]).T
    print("outer upper-left projection:\n",np.round(P[0].reshape(3,3),3))
    print("outer centre-left projection:\n",np.round(P[5].reshape(3,3),3))
    new=np.einsum("oci,ij->ocj",v,P)
    gammas=np.array([1,*np.exp(fit.x[3:5])])
    ne=sum(gammas[c]*np.einsum("oi,ij,oj->o",
                new[:,c],Rcs[c][np.ix_(I,I)],new[:,c]) for c in range(3))
    print("Projected/source spectral norm ratio:",
          np.round(np.sqrt(ne/totals),3))
    key=f"pad{padding}_{mode}"
    fits[key]=fit.x
np.savez("/work/prior_fits.npz",**fits)
np.savez("/work/spatial_geometry.npz",coords=coords,pad=pad,Q=Q)
