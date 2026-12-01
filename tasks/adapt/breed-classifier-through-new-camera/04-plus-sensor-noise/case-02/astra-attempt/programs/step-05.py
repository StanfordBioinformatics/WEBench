# WHY: Numerically analyze the stated camera equation, then solve a regularized
# linear-operator correction between weight tensors. No network is executed.
import numpy as np
from scipy.special import roots_jacobi
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import solve
P=np.load("/work/design_prior.npz")
src={k:np.asarray(W[k],dtype=np.float64).copy() for k in W if not k.startswith("cam_")}
C=P["C"]; mu=P["mu"]; mask=P["mask"]; H=P["H"]
R00=P["R00"]; R0b=P["R0b"]; Rbb=P["Rbb"]; masks=P["P"]
A=float(W["cam_gain"][0])*np.asarray(W["cam_mix"])
gam=np.asarray(W["cam_gamma"])
noise=np.asarray(W["cam_noise"])
Bvar=np.mean(np.diag(Rbb)/mask)
Umean=A@mu
Ucov=A@C@A.T
Uvar=np.diag(Ucov)*Bvar
q=2*A.sum(axis=1)
hn,hw=hermgauss(24)
hn=hn*np.sqrt(2); hw=hw/np.sqrt(np.pi)
means=[]; slopes=[]; residuals=[]; variances=[]; noises=[]
for c in range(3):
    tmean=(Umean[c]/q[c]+1)/2
    tvar=Uvar[c]/(4*q[c]**2)
    concentration=tmean*(1-tmean)/tvar-1
    aa=tmean*concentration
    bb=(1-tmean)*concentration
    z,w=roots_jacobi(160,bb-1,aa-1)
    w=w/w.sum()
    U=q[c]*z
    u=.5+.25*U
    v=np.clip(u[:,None]+np.sqrt(noise[0]**2+noise[1]**2*u[:,None])*hn[None,:],0,1)
    Y=2*((2*v)**gam[c]-1)
    EY=Y@hw
    EY2=(Y**2)@hw
    m=w@EY
    cov=w@((U-Umean[c])*EY)
    slope=cov/Uvar[c]
    ns=w@(EY2-EY**2)
    resid=w@((EY-m-slope*(U-Umean[c]))**2)
    means.append(m); slopes.append(slope); residuals.append(resid); noises.append(ns)
    variances.append(w@EY2-m*m)
    print("channel",c,"beta parameters",(aa,bb),
          "camera standardized mean",m,"affine slope",slope,
          "curvature residual std",np.sqrt(resid),"noise std",np.sqrt(ns))
means=np.array(means); slopes=np.array(slopes)
residuals=np.array(residuals); noises=np.array(noises)
L=slopes[:,None]*A
CorU=Ucov/np.sqrt(np.diag(Ucov)[:,None]*np.diag(Ucov)[None,:])
Cres=np.sqrt(residuals[:,None]*residuals[None,:])*CorU**2
Rn=Rbb**2/(masks*Bvar**2)
ev,V=np.linalg.eigh(Rn)
print("Curvature spatial metric eigenvalue range",ev[[0,-1]])
if ev[0]<0:
    Rn=(V*np.maximum(ev,0))@V.T
Cs=np.kron(C,R00)+np.kron(np.outer(mu,mu),H)
Cnoise=np.kron(np.diag(noises),np.diag(mask))
Ccurve=np.kron(Cres,Rn)
Cy=np.kron(L@C@L.T,Rbb)+Cnoise+Ccurve+np.kron(np.outer(means,means),H)
Csy=np.kron(C@L.T,R0b)+np.kron(np.outer(mu,means),H)
K=src["conv1_w"].reshape(32,45)
T=solve(Cy,Csy.T,assume_a="pos").T
K0=K@T
S=K@Cs@K.T
E=K0@Cy@K0.T
row_scale=np.sqrt(np.diag(S)/np.diag(E))
ms=np.kron(mu,mask); my=np.kron(means,mask)

def spower(X,p):
    e,V=np.linalg.eigh((X+X.T)/2)
    return (V*np.maximum(e,1e-12*e.max())**p)@V.T
Eh=spower(E,.5); Ei=spower(E,-.5)
OT=Ei@spower(Eh@S@Eh,.5)@Ei
candidates={"wiener":K0,"rownorm":row_scale[:,None]*K0,"jointnorm":OT@K0}
for name,Kn in candidates.items():
    out={k:v.copy() for k,v in src.items()}
    out["conv1_w"]=Kn.reshape(32,3,3,5)
    out["conv1_b"]=src["conv1_b"]+K@ms-Kn@my
    np.savez("/work/"+name+".npz",**out)
    signal=Kn@Cy@Kn.T
    err=S+signal-Kn@Csy.T@K.T-K@Csy@Kn.T
    dc=Kn.reshape(32,3,15).sum(-1)@L-K.reshape(32,3,15).sum(-1)
    dcq=np.einsum("ic,cd,id->i",dc,C,dc)
    noiseq=np.diag(Kn@Cnoise@Kn.T)
    print("\nDesign",name,
          "relative operator-error trace",np.trace(err)/np.trace(S),
          "mean DC-error energy",np.mean(dcq),
          "mean noise energy",np.mean(noiseq),
          "max weight",np.abs(Kn).max())
    print("weight-metric norm ratios",np.round(np.sqrt(np.diag(signal)/np.diag(S)),3))
print("\nPer-filter recoverable norm fractions",np.round(1/row_scale,3))
print("Source and estimate covariance eigenvalue ranges",np.linalg.eigvalsh(S)[[0,-1]],
      np.linalg.eigvalsh(E)[[0,-1]])
np.savez("/work/linear_design.npz",Cs=Cs,Cy=Cy,Csy=Csy,Cnoise=Cnoise,Ccurve=Ccurve,
         source_feature_metric=S,estimate_feature_metric=E,K0=K0,
         camera_mean=means,camera_slope=slopes,L=L,ms=ms,my=my,
         camera_curvature_variance=residuals,camera_noise_variance=noises,
         row_scale=row_scale)
