# WHY: Compare DC-constrained approximations under first-layer and algebraically composed conv1/conv2 kernel metrics.
import numpy as np
from scipy.linalg import solve

W=np.load("/work/source_weights.npz")
w=W["conv1_w"]
w2=W["conv2_w"]
alpha,rho=3.25,.953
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

# Algebraic Gram of the fixed conv2 stencil, with conv1's stride included.
stencil=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
v2=w2.reshape(64,32,15)
cross={}
for i,a in enumerate(stencil):
    for j,b in enumerate(stencil):
        key=tuple(2*(a-b))
        if key not in cross:
            cross[key]=np.zeros((32,32))
        cross[key]+=v2[:,:,i].T@v2[:,:,j]
H2=np.zeros((480,480))
for (y,x),G in cross.items():
    A=cov[(delta[:,:,0]+y)%N,(delta[:,:,1]+x)%N]
    H2+=np.kron(G,A)
H2=(H2+H2.T)/2
H1=np.kron(np.diag(n2),S)
ids=np.array([15*o+i for o in range(32) for i in inside])
source=w.transpose(0,2,3,1).reshape(480,3)
dc=w.sum(axis=(2,3))
constraint=np.kron(np.eye(32),np.ones((1,9)))
q=solve(T,np.ones(9),assume_a="pos")
q/=q.sum()
carrier=dc[:,:,None]*q[None,None,:]
def energies(k):
    return np.einsum("oci,cd,ij,odj->o",k,R,T,k)
source_energy=np.einsum("oci,cd,ij,odj->o",w.reshape(32,3,15),R,S,w.reshape(32,3,15))
base_energy=energies(carrier)

def kernel_error(k,H):
    flat=np.zeros_like(source)
    flat[ids]=k.transpose(0,2,1).reshape(288,3)
    e=flat-source
    return float(np.einsum("ic,ij,jd,cd->",e,H,e,R))

print("source kernel metric energies:",kernel_error(np.zeros((32,3,9)),H1),
      kernel_error(np.zeros((32,3,9)),H2))
saved={}
for lam in (0,.25,.5,1,2):
    H=H1+lam*H2
    G=H[np.ix_(ids,ids)]
    rhs=H[ids]@source
    p=solve(G,rhs,assume_a="pos")
    Q=solve(G,constraint.T,assume_a="pos")
    p+=Q@solve(constraint@Q,dc-constraint@p,assume_a="pos")
    p=p.reshape(32,9,3).transpose(0,2,1)
    gain=np.sqrt(np.maximum(source_energy-base_energy,0)/
                 np.maximum(energies(p)-base_energy,1e-15))
    pn=carrier+(p-carrier)*gain[:,None,None]
    print("lambda",lam,
          "raw errors",np.round([kernel_error(p,H1),kernel_error(p,H2)],5),
          "energy-matched errors",np.round([kernel_error(pn,H1),kernel_error(pn,H2)],5),
          "gain range",np.round([gain.min(),gain.max()],4))
    saved["raw_"+str(lam)]=p.reshape(32,3,3,3)
    saved["matched_"+str(lam)]=pn.reshape(32,3,3,3)
np.savez("/work/kernel_designs.npz",**saved)
np.savez("/work/kernel_metrics.npz",S=S,T=T,R=R,H1=H1,H2=H2,ids=ids)
