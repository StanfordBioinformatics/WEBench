# WHY: Construct weight-only, finite-image inverse-blur projections and measure their operator residuals.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
N=64
k=np.arange(N)
omega=np.pi*k/(N-1)
F=np.cos(np.arange(N)[:,None]*omega[None,:])*np.sqrt(2/(N-1))
F[:,[0,-1]]/=np.sqrt(2)
B=np.load("/work/blur_matrix.npy")
beta=np.cos(omega[:,None]*np.arange(-5,6))@d["cam_blur"]
print("Blur eigendecomposition residual:",np.max(abs(B@F-F*beta)))
positions=2*np.arange(32)
def shifted_basis(offset):
    ix=positions+offset
    out=np.zeros((32,N))
    valid=(ix>=0)&(ix<N)
    out[valid]=F[ix[valid]]
    return out
H=np.stack([shifted_basis(i) for i in range(-1,2)])
V=np.stack([shifted_basis(i) for i in range(-2,3)])
HH=np.einsum("apf,bpf->abf",H,H)
VV=np.einsum("apf,bpf->abf",V,V)
lap=4*np.sin(omega/2)**2
Q=lap[:,None]+lap[None,:]+(2*np.pi/N)**2
bb=beta[:,None]*beta[None,:]
def gram(s):
    return np.einsum("abf,cdg,fg->acbd",HH,VV,s,optimize=True).reshape(15,15)
U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
U/=np.linalg.norm(U,axis=1,keepdims=True)
w=d["conv1_w"]
wr=np.einsum("ac,ocij->oaij",U,w).reshape(32,3,15)
results={}
for power in [0.,0.75,1.,1.25,1.5,2.]:
    P=Q**(-power)
    G=gram(P*bb**2)
    C=gram(P*bb)
    T=gram(P)
    transform=solve(G,C,assume_a="pos")
    wp=np.einsum("ab,ocb->oca",transform,wr)
    def err(z):
        return np.einsum("oci,ij,ocj->",z,G,z)-2*np.einsum("oci,ij,ocj->",z,C,wr)+np.einsum("oci,ij,ocj->",wr,T,wr)
    base=np.einsum("oci,ij,ocj->",wr,T,wr)
    print("power",power, "Gram condition",np.linalg.cond(G),
          "RMS coefficient gain",np.linalg.norm(wp)/np.linalg.norm(wr),
          "relative weighted error, original/corrected",np.sqrt(err(wr)/base),np.sqrt(err(wp)/base),
          "DC relative change",np.linalg.norm(wp.sum(2)-wr.sum(2))/np.linalg.norm(wr.sum(2)))
    results[str(power)]=transform
np.savez("/work/first_layer_projection.npz", **results)
np.savez("/work/projection_basis.npz", F=F, beta=beta, Q=Q, U=U, HH=HH, VV=VV)
