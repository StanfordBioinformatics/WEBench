# WHY: Build a constrained weight-only refinement using convolutional kernel products.
# The objective balances first-layer kernel error and conv1-conv2 composite-kernel error.
# ReLUs are not evaluated; these are algebraic products of supplied weight tensors.
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize

G=np.load("/work/projection_geometry.npz")
F=np.asarray(W["conv1_w"],dtype=np.float64).reshape(32,45)
V2=np.asarray(W["conv2_w"],dtype=np.float64)
Ct,Cts,Cs=G["Ct"],G["Cts"],G["Cs"]
base=G["base"]
proj=F@G["T"].T
initial=np.load("/work/norm_restored.npz")["conv1_w"].reshape(32,27)
power=G["source_power"]
basepower=np.einsum("oi,ij,oj->o",base,Ct,base)
radii=np.sqrt(power-basepower)
At=np.kron(np.eye(3),np.ones((1,9)))
Nul=null_space(At)
chol=np.linalg.cholesky(Nul.T@Ct@Nul)
R=Nul@np.linalg.inv(chol.T)
assert np.max(np.abs(R.T@Ct@R-np.eye(24)))<1e-8

# Maps from first-layer coefficients to the algebraically composed kernels.
effcoords=np.array([(y,x) for y in range(-5,6) for x in range(-4,5)])
lookup={tuple(t):i for i,t in enumerate(effcoords)}
srcpos=[(y,x) for y in range(-1,2) for x in range(-2,3)]
tgtpos=[(y,x) for y in range(-1,2) for x in range(-1,2)]
def product_map(pos):
    A=np.zeros((64,99,32*len(pos)))
    for uy in range(5):
        for ux in range(3):
            sy,sx=2*(uy-2),2*(ux-1)
            for j,(y,x) in enumerate(pos):
                t=lookup[(y+sy,x+sx)]
                A[:,t,np.arange(32)*len(pos)+j]+=V2[:,:,uy,ux]
    return A
As=product_map(srcpos)
A=product_map(tgtpos)
source_products=np.einsum("oki,ci->ock",As,F.reshape(32,3,15).transpose(1,0,2).reshape(3,480))

p=np.load("/work/spectral_metric_estimates.npz")["folded_0.06"]
alpha,blur=p[:2]
N=512
ff=2*np.pi*np.fft.fftfreq(N)
ky,kx=np.meshgrid(ff,ff,indexing="ij")
lap=4*np.sin(ky/2)**2+4*np.sin(kx/2)**2
rad2=ky*ky+kx*kx
dy=effcoords[:,None,0]-effcoords[None,:,0]
dx=effcoords[:,None,1]-effcoords[None,:,1]
def cov(a,bl):
    ps=(.06**2+lap)**(-a/2)*np.exp(-bl*bl*rad2)
    c=np.fft.ifft2(ps).real
    c/=c[0,0]
    return c[dy%N,dx%N]

Hcomp=np.zeros((864,864))
rhscomp=np.zeros(864)
constant=0.
for K,Q in [(cov(alpha,blur),G["Ql"]),(cov(alpha+.4,blur+.15),G["Qc"])]:
    KA=np.einsum("ij,ojk->oik",K,A,optimize=True)
    Hsp=np.einsum("oki,okj->ij",A,KA,optimize=True).reshape(32,9,32,9)
    Hcomp+=np.einsum("oipj,ab->oaipbj",Hsp,Q).reshape(864,864)
    Kg=np.einsum("ij,ocj->oci",K,source_products,optimize=True)
    rhs_modes=np.einsum("oki,ock->ic",A,Kg,optimize=True).reshape(32,9,3)
    rhscomp+=np.einsum("oib,ab->oai",rhs_modes,Q).reshape(-1)
    constant+=np.einsum("oai,ab,obi->",source_products,Q,Kg,optimize=True)
d=np.sum(V2*V2,axis=(0,2,3))
Hdiag=np.kron(np.diag(d),Ct)
rhsdiag=(d[:,None]*(F@Cts.T)).reshape(-1)
diagconstant=np.dot(d,power)
H=Hdiag+Hcomp
rhs=rhsdiag+rhscomp

def unpack(u):
    z=u.reshape(32,24)
    z=z*(radii/np.linalg.norm(z,axis=1))[:,None]
    return base+z@R.T,z
def objective(u):
    X,z=unpack(u)
    x=X.ravel()
    gradx=2*(H@x-rhs).reshape(32,27)
    gradz=gradx@R
    norms=np.linalg.norm(u.reshape(32,24),axis=1)
    unit=z/radii[:,None]
    gradz=(gradz-unit*np.sum(gradz*unit,axis=1,keepdims=True))*(radii/norms)[:,None]
    value=x@(H@x)-2*np.dot(rhs,x)+constant+diagconstant
    return value,gradz.ravel()

u0=((initial-base)@Ct@R).ravel()
start=objective(u0)[0]
res=minimize(objective,u0,jac=True,method="L-BFGS-B",
             options={"maxiter":250,"ftol":1e-12,"gtol":1e-8,"maxls":30})
X,z=unpack(res.x)
np.savez("/work/composite_refined.npz",conv1_w=X.reshape(32,3,3,3),
         conv1_b=np.asarray(W["conv1_b"],dtype=np.float64).copy())
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("optimizer:",res.success,res.message,"iterations:",res.nit)
print("weight objective:",start,"->",res.fun)
for name,Y in [("norm_restored",initial),("composite_refined",X)]:
    y=Y.ravel()
    first=y@(Hdiag@y)-2*np.dot(rhsdiag,y)+diagconstant
    second=y@(Hcomp@y)-2*np.dot(rhscomp,y)+constant
    cross=np.einsum("oi,ij,oj->o",Y,Cts,F)
    yp=np.einsum("oi,ij,oj->o",Y,Ct,Y)
    print(name,"first-kernel error",first,"composite-kernel error",second)
    print(" per-filter metric cosine:",cross/np.sqrt(yp*power))
    print(" max norm error:",np.max(np.abs(yp/power-1)))
    print(" max DC error:",np.max(np.abs(Y@At.T-F.reshape(32,3,15).sum(axis=2))))
change=X-initial
print("relative change in metric norm:",np.sqrt(np.einsum("oi,ij,oj->o",change,Ct,change)/power))
np.savez("/work/composite_objective.npz",Hcomp=Hcomp,rhscomp=rhscomp,constant=constant,
         Hdiag=Hdiag,rhsdiag=rhsdiag,diagconstant=diagconstant,R=R,radii=radii)
