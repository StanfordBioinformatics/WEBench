# WHY: Compute a bounded affine inverse of the camera response and a DC-preserving
# inverse-blur projection using only camera parameters and source kernel tensors.
import numpy as np
from scipy.linalg import solve
z = np.load("/work/source_arrays.npz")
A = z["cam_gain"][0]*z["cam_mix"]
gam = z["cam_gamma"]
r = A.sum(axis=1)
u0,u1 = (1-r)/2,(1+r)/2
y0,y1 = .5*(2*u0)**gam,.5*(2*u1)**gam
# Chebyshev affine approximation of the convex inverse u(y).
a = (u1-u0)/(y1-y0)
sec_b = u0-a*y0
ystar = .5*(a*gam)**(gam/(1-gam))
ustar = .5*(2*ystar)**(1/gam)
gap = a*ystar+sec_b-ustar
bb = sec_b-gap/2
# Standardized inverse: x_u = a*x_y + e.
e = 4*(.5*a+bb-.5)
L = np.linalg.solve(A,np.diag(a))
d = np.linalg.solve(A,e)
print("Inverse response slopes:",a)
print("Inverse response standardized offsets:",e)
print("Worst-case response inversion errors (u):",gap/2)
print("Inverse colour/response matrix:\n",L)
print("Original-space standardized offset:",d)

n=256
om=2*np.pi*np.fft.fftfreq(n)
oy,ox=np.meshgrid(om,om,indexing="ij")
offsets=np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
phase=np.exp(1j*(oy.ravel()[:,None]*offsets[:,0]+ox.ravel()[:,None]*offsets[:,1]))
b=z["cam_blur"]
B1=sum(b[t+5]*np.cos(t*om) for t in range(-5,6))
B=(B1[:,None]*B1[None,:]).ravel()
S=(1/((2*np.pi/64)**2+oy**2+ox**2)).ravel()
def gram(weight):
    return np.real(phase.conj().T@(weight[:,None]*phase))/(n*n)
C=gram(S); H=gram(S*B); G=gram(S*B*B)
ones=np.ones(15)
v=solve(G,ones,assume_a="pos")
M=solve(G,H,assume_a="pos")
M+=np.outer(v,(ones-ones@M)/(ones@v))
print("Blur operator condition number:",np.linalg.cond(G))
print("DC-preserving inverse-blur coefficient map:\n",np.round(M,3))
K=z["conv1_w"].reshape(32,3,15)
Q=np.einsum("ij,ocj->oci",M,K)
# Minimum-energy kernel with a given DC value, for a norm-preserving option.
qdc=v/(ones@v)
Q0=K.sum(axis=2)[:,:,None]*qdc
R=Q-Q0
def energy(k,metric):
    # Fixed RGB correlation metric; no photographs or activations are used.
    rgb=.1*np.eye(3)+.9*np.ones((3,3))
    return np.einsum("oci,cd,odj,ij->o",k,rgb,k,metric)
E=energy(K,C); E0=energy(Q0,G); ER=energy(R,G)
rho=np.sqrt(np.maximum(E-E0,0)/np.maximum(ER,1e-20))
QN=Q0+rho[:,None,None]*R
res=E+energy(Q,G)-2*np.einsum("oci,cd,odj,ij->o",
    Q,.1*np.eye(3)+.9*np.ones((3,3)),K,H)
resn=E+energy(QN,G)-2*np.einsum("oci,cd,odj,ij->o",
    QN,.1*np.eye(3)+.9*np.ones((3,3)),K,H)
print("filter | projected/source norm | AC norm restoration | normalized kernel residual")
for i in range(32):
    print(i, round(np.sqrt(energy(Q,G)[i]/E[i]),4),
          round(rho[i],4),round(np.sqrt(res[i]/E[i]),4),
          round(np.sqrt(resn[i]/E[i]),4))
print("Deblurred weight ranges:",Q.min(),Q.max(),QN.min(),QN.max())
np.savez("/work/operator_design.npz",L=L,d=d,a=a,e=e,
         M=M,C=C,H=H,G=G,Q=Q.reshape(32,3,3,5),QN=QN.reshape(32,3,3,5),
         rho=rho,offsets=offsets)
