# WHY: Construct the final first layer by constrained optimization of kernel tensors only:
# preserve DC and spectral energy, while minimizing first-layer and composed-kernel discrepancies.
import numpy as np
from scipy.linalg import solve, null_space
from scipy.optimize import minimize

W=np.load("/work/source_weights.npz")
w=W["conv1_w"].astype(np.float64)
w2=W["conv2_w"].astype(np.float64)
alpha,rho,lam=3.3,.95,.5
N=256
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
spec=(fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)
cov=np.fft.ifft2(spec).real
cov/=cov[0,0]
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inside=np.flatnonzero(abs(pos[:,1])<=1)
delta=pos[:,None,:]-pos[None,:,:]
S=cov[delta[:,:,0]%N,delta[:,:,1]%N]
T=S[np.ix_(inside,inside)]
R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
n2=np.sum(w2*w2,axis=(0,2,3))

centres1=2*np.arange(32)
ym=(centres1[:,None]+pos[None,:,0]>=0)&(centres1[:,None]+pos[None,:,0]<64)
xm=(centres1[:,None]+pos[None,:,1]>=0)&(centres1[:,None]+pos[None,:,1]<64)
mask1=(ym.astype(float).T@ym/32)*(xm.astype(float).T@xm/32)
Sp=S*mask1
H1=np.kron(np.diag(n2),Sp)
H1interior=np.kron(np.diag(n2),S)

# Exact padding factors for the algebraic conv2-conv1 kernel product.
stencil=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
v2=w2.reshape(64,32,15)
centres2=2*np.arange(16)
ym2=[]; xm2=[]
for ay,ax in stencil:
    oy=centres2+ay
    ox=centres2+ax
    iy=2*oy[:,None]+pos[None,:,0]
    ix=2*ox[:,None]+pos[None,:,1]
    ym2.append(((oy[:,None]>=0)&(oy[:,None]<32)&(iy>=0)&(iy<64)).astype(float))
    xm2.append(((ox[:,None]>=0)&(ox[:,None]<32)&(ix>=0)&(ix<64)).astype(float))
H2=np.zeros((480,480))
for a,pa in enumerate(stencil):
    for b,pb in enumerate(stencil):
        dy,dx=2*(pa-pb)
        Cs=cov[(delta[:,:,0]+dy)%N,(delta[:,:,1]+dx)%N]
        valid=(ym2[a].T@ym2[b]/16)*(xm2[a].T@xm2[b]/16)
        H2+=np.kron(v2[:,:,a].T@v2[:,:,b],Cs*valid)
H2=(H2+H2.T)/2
H=H1+lam*H2

ids=np.array([15*o+i for o in range(32) for i in inside])
source=w.transpose(0,2,3,1).reshape(480,3)
G=H[np.ix_(ids,ids)]
rhs=H[ids]@source
A=np.kron(np.eye(32),np.ones((1,9)))
dc=w.sum(axis=(2,3))
p=solve(G,rhs,assume_a="pos")
Q=solve(G,A.T,assume_a="pos")
p+=Q@solve(A@Q,dc-A@p,assume_a="pos")
p=p.reshape(32,9,3).transpose(0,2,1)

q=solve(T,np.ones(9),assume_a="pos")
q/=q.sum()
carrier=dc[:,:,None]*q[None,None,:]
source_energy=np.einsum("oci,cd,ij,odj->o",w.reshape(32,3,15),R,S,w.reshape(32,3,15))
base_energy=np.einsum("oci,cd,ij,odj->o",carrier,R,T,carrier)
radius2=source_energy-base_energy
assert np.all(radius2>0)
radius=np.sqrt(radius2)

# Coordinates for the zero-DC subspace, whitened in the spectral metric.
U0=null_space(np.ones((1,9)))
ev,vec=np.linalg.eigh(U0.T@T@U0)
U=U0@(vec@np.diag(ev**-.5)@vec.T)
er,vr=np.linalg.eigh(R)
Rhalf=vr@np.diag(np.sqrt(er))@vr.T
Rinvhalf=vr@np.diag(er**-.5)@vr.T
z0=np.einsum("ab,obi,ij,jk->oak",Rhalf,p-carrier,T,U)
z0*= (radius/np.linalg.norm(z0.reshape(32,-1),axis=1))[:,None,None]
constant=float(np.einsum("ic,ij,jd,cd->",source,H,source,R))

def unpack(v):
    v=v.reshape(32,3,8)
    norms=np.linalg.norm(v.reshape(32,-1),axis=1)
    z=v*(radius/norms)[:,None,None]
    k=carrier+np.einsum("ab,obk,jk->oaj",Rinvhalf,z,U)
    return k,z,norms

def objective(v):
    k,z,norms=unpack(v)
    kf=k.transpose(0,2,1).reshape(288,3)
    hk=G@kf
    value=float(np.sum(kf*(hk@R))-2*np.sum(kf*(rhs@R))+constant)
    gk=(2*(hk-rhs)@R).reshape(32,9,3).transpose(0,2,1)
    gz=np.einsum("ab,oaj,jk->obk",Rinvhalf,gk,U)
    tangent=gz-z*(np.sum(gz*z,axis=(1,2))/radius2)[:,None,None]
    grad=tangent*(radius/norms)[:,None,None]
    return value,grad.ravel()

initial=objective(z0.ravel())[0]
result=minimize(objective,z0.ravel(),jac=True,method="L-BFGS-B",
                options={"maxiter":1500,"ftol":1e-13,"gtol":1e-8,"maxls":40,"maxcor":20})
k,_,_=unpack(result.x)
k=k.reshape(32,3,3,3).astype(np.float64)
b=W["conv1_b"].astype(np.float64).copy()

def err(kernel,metric):
    e=-source.copy()
    e[ids]+=kernel.reshape(32,3,9).transpose(0,2,1).reshape(288,3)
    return float(np.einsum("ic,ij,jd,cd->",e,metric,e,R))

baseline=np.load("/work/kernel_designs.npz")["matched_0"]
print("optimizer:",result.success,result.message,"iterations:",result.nit)
print("combined objective, initial -> final:",initial,result.fun)
print("baseline kernel errors (interior, padded, composed-padded):",
      [err(baseline,m) for m in (H1interior,H1,H2)])
print("final kernel errors (interior, padded, composed-padded):",
      [err(k,m) for m in (H1interior,H1,H2)])
energy=np.einsum("oci,cd,ij,odj->o",k.reshape(32,3,9),R,T,k.reshape(32,3,9))
print("max DC error:",np.max(abs(k.sum(axis=(2,3))-dc)))
print("max relative spectral-energy error:",np.max(abs(energy/source_energy-1)))
print("bias unchanged:",np.array_equal(b,W["conv1_b"]))
print("weight range:",k.min(),k.max())
np.savez("/work/answer.npz",conv1_w=k,conv1_b=b)
np.savez("/work/final_design_diagnostics.npz",alpha=alpha,rho=rho,lam=lam,
         H1=H1,H2=H2,H1interior=H1interior,S=S,T=T,R=R,
         source_energy=source_energy,final_energy=energy,
         initial_objective=initial,final_objective=result.fun)
