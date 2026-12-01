# WHY: Refine the weight-only metric for zero-padding geometry, then project
# kernels with exact per-colour DC constraints and restore their quadratic norms.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
D=np.load("/work/projection_design.npz")
G=np.load("/work/padding_metric.npz")
Q=D["Q"];pos=D["coords"];take=G["take"]
H=G["pair"];h=G["marginal"];mu=G["inferred_mean"]
w=S["conv1_w"].reshape(32,45)
v=np.einsum("ac,ocuv->oauv",Q,S["conv1_w"]).reshape(32,3,15)
N=512
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
delta=pos[:,None,:]-pos[None,:,:]
iy,ix=delta[:,:,0]%N,delta[:,:,1]%N
Cmean=np.einsum("c,d,ij->cidj",mu,mu,H-h[:,None]*h[None,:]).reshape(45,45)
mean_energy=np.einsum("oi,ij,oj->o",w,Cmean,w)
sigma=.3
extra=.5
def spatial(alpha,fc):
    spec=(r2+fc*fc)**(-alpha/2)*np.exp(-4*np.pi**2*sigma*sigma*r2)
    c=np.fft.ifft2(spec).real
    return c[iy,ix]/c[0,0]
def make_metric(theta):
    alpha,logfc=theta[:2]
    lam=np.exp(theta[2:])
    c0=spatial(alpha,np.exp(logfc))
    c1=spatial(alpha+extra,np.exp(logfc))
    Cs=np.stack([c0,c1,c1])
    norms=np.einsum("oai,aij,ij,oaj,a->o",v,Cs,H,v,lam)+mean_energy
    return norms,Cs,lam
def objective(theta):
    return np.log(make_metric(theta)[0])
theta0=np.array([2.67,np.log(.0054),np.log(3.923),np.log(.1459),np.log(.039)])
fit=least_squares(objective,theta0,
                  bounds=([1.5,np.log(1/512),-4,-8,-8],[4.5,np.log(1/8),4,2,2]),
                  max_nfev=150,ftol=1e-10,xtol=1e-10,gtol=1e-10)
norms,Cs,lam=make_metric(fit.x)
Cpix=np.einsum("ac,ad,a,aij->cidj",Q,Q,lam,Cs).reshape(45,45)
Ceff=np.tile(H,(3,3))*Cpix+Cmean
A=Ceff[np.ix_(take,take)]
B=Ceff[take]
R=np.kron(np.eye(3),np.ones((1,15)))
T=np.kron(np.eye(3),np.ones((1,9)))
U=np.linalg.solve(A,T.T)
P0=np.linalg.solve(A,B)
P=P0+U@np.linalg.solve(T@U,R-T@P0)
target=w@P.T
dc=w@R.T
base=dc@np.linalg.solve(T@U,U.T)
ac=target-base
def norm(a,C):
    return np.einsum("oi,ij,oj->o",a,C,a)
es=norm(w,Ceff); eb=norm(base,A); ea=norm(ac,A)
g=np.maximum(1.,np.sqrt(np.maximum(es-eb,0)/np.maximum(ea,1e-15)))
m=np.einsum("c,i->ci",mu,h).ravel()
np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("Metric alpha, fc:",fit.x[0],np.exp(fit.x[1]))
print("Colour scales:",lam,"log-norm RMS",np.sqrt(np.mean(np.log(norms)**2)))
print("Norm restoration gains:",g)
for strength,name in [(0.,"padding_projection"),(.5,"padding_half_restore"),(1.,"padding_restore")]:
    t=base+(1+strength*(g-1))[:,None]*ac
    emb=np.zeros_like(w);emb[:,take]=t
    # Preserve the inferred grid-average first-layer centering.
    db=(w-emb)@m
    bias=S["conv1_b"]+db
    np.savez("/work/"+name+".npz",conv1_w=t.reshape(32,3,3,3).astype(np.float64),
             conv1_b=bias.astype(np.float64))
    e=emb-w
    print(name,"mean padding metric relative error",np.mean(norm(e,Ceff)/es),
          "mean interior relative error",np.mean(norm(e,Cpix)/norm(w,Cpix)),
          "bias adjustment range",db.min(),db.max(),
          "max DC discrepancy",abs(t@T.T-dc).max())
for name in ["projection","half_restore","restore"]:
    t=np.load("/work/"+name+".npz")["conv1_w"].reshape(32,27)
    emb=np.zeros_like(w);emb[:,take]=t
    e=emb-w
    print("Earlier",name,"padding relative error",np.mean(norm(e,Ceff)/es),
          "interior relative error",np.mean(norm(e,Cpix)/norm(w,Cpix)))
np.savez("/work/final_metric.npz",pixel_covariance=Cpix,effective_covariance=Ceff,
         take=take,mean_direction=m,parameters=fit.x,colour_scales=lam,
         projection=target,base=base,gains=g)
