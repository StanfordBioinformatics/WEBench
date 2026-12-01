# WHY: Build the final analytic inverse-camera conv1, with finite-border covariance
# and regularized moment correction. Preserve all later source weights exactly.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
from scipy.linalg import eigh
z=np.load("/work/source_weights.npz")
pr=np.load("/work/finite_prior.npz")
mu,C=pr["mu"],pr["C"]
ell,power=float(pr["ell"]),float(pr["power"])
A=z["cam_gain"][0]*z["cam_mix"]
blur=z["cam_blur"]
ac=np.convolve(blur,blur)
o=np.array([(i,j) for i in range(-10,11) for j in range(-10,11)])
s0=np.dot((ac[:,None]*ac[None,:]).ravel(),
          np.exp(-(np.sqrt((o*o).sum(1))/ell)**power))
V=A@C@A.T*s0; mz=A@mu; vz=np.diag(V)
my=[]; slopes=[]; residual=[]; sensor=[]
ng,gw=roots_hermitenorm(48); gw/=np.sqrt(2*np.pi)
for c in range(3):
    row=A[c].sum()
    lo=.5-.5*row; hi=.5+.5*row
    um=.5+.25*mz[c]; uv=vz[c]/16
    tm=(um-lo)/(hi-lo); tv=uv/(hi-lo)**2
    concentration=tm*(1-tm)/tv-1
    alpha=tm*concentration; beta=(1-tm)*concentration
    nodes,ww=roots_jacobi(120,beta-1,alpha-1); ww/=ww.sum()
    u=lo+(hi-lo)*(nodes+1)/2
    zz=4*(u-.5)
    sig=np.sqrt(z["cam_noise"][0]**2+z["cam_noise"][1]**2*u)
    vv=np.clip(u[:,None]+sig[:,None]*ng,0,1)
    yy=2*((2*vv)**z["cam_gamma"][c]-1)
    conditional=yy@gw
    conditional_var=(yy*yy)@gw-conditional**2
    m=ww@conditional
    slope=np.dot(ww,(zz-mz[c])*(conditional-m))/vz[c]
    nonlinear=np.dot(ww,(conditional-m)**2)-slope*slope*vz[c]
    my.append(m); slopes.append(slope)
    residual.append(max(nonlinear,0)); sensor.append(ww@conditional_var)
my=np.array(my); slopes=np.array(slopes)
residual=np.array(residual); sensor=np.array(sensor)
D=np.diag(slopes)
cc=A@C@A.T
corr=cc/np.sqrt(np.diag(cc)[:,None]*np.diag(cc)[None,:])
nl=np.sqrt(residual[:,None]*residual[None,:])*corr**2
def kron(a,b):
    return np.einsum("cd,pq->cpdq",a,b).reshape(45,45)
vm=pr["vm"]; mc=pr["maskcov"]
Sx=kron(C,pr["sxx"])+kron(np.outer(mu,mu),mc)
Cxy=kron(C@A.T@D,pr["sxy"])+kron(np.outer(mu,my),mc)
P=kron(D@cc@D,pr["syy"])+kron(nl,pr["syy2"]/s0**2)
P+=np.diag(np.repeat(sensor,15)*np.tile(vm,3))
P+=kron(np.outer(my,my),mc)
W1=z["conv1_w"].reshape(32,45)
cross=W1@Cxy
K0=np.linalg.solve(P,cross.T).T
S=W1@Sx@W1.T
Q=K0@P@K0.T
v=np.diag(S); q=np.diag(Q)
def sympow(m,e):
    val,vec=eigh((m+m.T)/2)
    return (vec*np.maximum(val,1e-13)**e)@vec.T
tau=float(pr["uncertainty"])*np.trace(S)/32
Sr=S+tau*np.eye(32); Qr=Q+tau*np.eye(32)
root=sympow(Sr,.5)
T=root@sympow(root@Qr@root,-.5)@root
Kreg=T@K0
Kreg*=np.sqrt(v/np.diag(Kreg@P@Kreg.T))[:,None]
Kdiag=K0*np.sqrt(v/q)[:,None]
mx=np.repeat(mu,15)*np.tile(vm,3)
myflat=np.repeat(my,15)*np.tile(vm,3)
targetmean=z["conv1_b"]+W1@mx
names=[k for k in z.files if not k.startswith("cam_")]
def save(path,K):
    out={k:np.array(z[k],dtype=np.float64) for k in names}
    out["conv1_w"]=np.asarray(K.reshape(32,3,3,5),dtype=np.float64)
    out["conv1_b"]=np.asarray(targetmean-K@myflat,dtype=np.float64)
    np.savez(path,**out)
save("/work/answer.npz",Kreg)
save("/work/candidate_diag.npz",Kdiag)
save("/work/candidate_mmse.npz",K0)
print("Scalar camera mean:",my,"linear slopes:",slopes)
print("regularization tau:",tau)
print("squared correlations before moment correction:",np.round(q/v,3))
for label,K in [("MMSE",K0),("diagonal moments",Kdiag),("regularized joint moments (answer)",Kreg)]:
    cov=K@P@K.T
    err=np.trace(S+cov-2*K@cross.T)
    print(label, "coefficient norm",np.linalg.norm(K),
          "weight/covariance operator error",err,
          "relative covariance residual",np.linalg.norm(cov-S)/np.linalg.norm(S))
print("regularized T off-diagonal rms:",
      np.sqrt(np.mean((T-np.diag(np.diag(T)))**2)))
print("answer first bias:",targetmean-Kreg@myflat)
np.savez("/work/final_design_analysis.npz",S=S,Q=Q,P=P,cross=cross,K=Kreg,K0=K0,
         Kdiag=Kdiag,T=T,tau=tau,my=my,slopes=slopes,residual=residual,sensor=sensor,
         s0=s0,targetmean=targetmean)
