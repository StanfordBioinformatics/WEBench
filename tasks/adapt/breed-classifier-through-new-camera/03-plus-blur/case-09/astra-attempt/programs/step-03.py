# WHY: Compute an affine camera calibration and a frequency-domain, weight-only inverse-blur projection.
import numpy as np
from scipy.special import roots_jacobi

A = np.load("/work/source_arrays.npz")
M = A["cam_gain"][0]*A["cam_mix"]
gamma = A["cam_gamma"]
s = M.sum(1)

# Integrals against Beta(2,2) intensity weighting, not network examples.
z, q = roots_jacobi(128, 1, 1)
t = (z+1)/2
q = q/q.sum()
u = 0.5 + (t[:,None]-0.5)*s
y = 0.5*(2*u)**gamma
uy_mean = q @ y
var_y = q @ ((y-uy_mean)**2)
cov_uy = q @ ((u-0.5)*(y-uy_mean))
slope = cov_uy/var_y
offset = slope*(2-4*uy_mean)  # standardized inverse: x_u = slope*x_y + offset
B = np.linalg.solve(M, np.diag(slope))
d = np.linalg.solve(M, offset)
print("inverse response slopes:", slope)
print("inverse response standardized offsets:", offset)
print("inverse affine RGB matrix:\n", B)
print("inverse affine standardized RGB offset:", d)
print("per-channel response-calibration RMS in u:",
      np.sqrt(q @ ((0.5+0.25*(slope*(4*y-2)+offset)-u)**2)))

n = 256
omega = 2*np.pi*np.fft.fftfreq(n)
oh, ow = np.meshgrid(omega, omega, indexing="ij")
spec = 1/(oh**2+ow**2+(2*np.pi/64)**2)
spec /= spec.sum()
kh = np.arange(-5,6)
H1 = np.cos(omega[:,None]*kh) @ A["cam_blur"]
H = H1[:,None]*H1[None,:]
positions = np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
F = np.exp(1j*(oh.reshape(-1,1)*positions[:,0]+ow.reshape(-1,1)*positions[:,1]))
p = spec.ravel()
hv = H.ravel()
P = np.real(F.conj().T @ (p[:,None]*F))
R = np.real(F.conj().T @ ((p*hv)[:,None]*F))
Q = np.real(F.conj().T @ ((p*hv*hv)[:,None]*F))
c = np.ones(15)
K = np.block([[Q,c[:,None]],[c[None,:],np.zeros((1,1))]])
D = np.linalg.solve(K,np.vstack((R,c[None,:])))[:15]
w = A["conv1_w"].reshape(32,3,15)
wd = np.einsum("ij,ocj->oci",D,w)
C = 0.9*np.ones((3,3))+0.1*np.eye(3)
def energy(a, T, b):
    return np.einsum("oci,cd,ij,odj->o",a,C,T,b)
Es = energy(w,P,w)
Ed = energy(wd,Q,wd)
cross = energy(wd,R,w)
corr = cross/np.sqrt(Es*Ed)

# Exact spectral-energy preservation subject to the same per-colour DC sums.
base = np.linalg.solve(Q,c)
base /= c@base
wd0 = w.sum(2)[:,:,None]*base[None,None,:]
v = wd-wd0
E0 = energy(wd0,Q,wd0)
Ev = energy(v,Q,v)
alpha = np.sqrt(np.maximum(Es-E0,0)/Ev)
we = wd0 + alpha[:,None,None]*v
Ee = energy(we,Q,we)
print("per-filter: projected/source norm, correlation, detail energy correction")
for j in range(32):
    print(j, round(float(np.sqrt(Ed[j]/Es[j])),4), round(float(corr[j]),4),
          round(float(alpha[j]),4))
print("DC preservation error:", np.max(np.abs(we.sum(2)-w.sum(2))))
print("energy preservation error:", np.max(np.abs(Ee/Es-1)))
print("source/deconvolved/energy-matched coefficient norms:",
      np.linalg.norm(w),np.linalg.norm(wd),np.linalg.norm(we))
np.savez("/work/analytic_design.npz", B=B,d=d,slope=slope,offset=offset,
         P=P,R=R,Q=Q,D=D,C=C,w_projected=wd,w_equalized=we,
         positions=positions)
