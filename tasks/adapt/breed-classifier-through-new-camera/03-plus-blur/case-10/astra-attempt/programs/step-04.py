# WHY: Derive affine gamma compensation and weight-only spectral deconvolution matrices.
import numpy as np
from numpy.polynomial.legendre import leggauss
d = np.load("/work/source_arrays.npz")
gamma = d["cam_gamma"]
a = d["cam_gain"][0] * d["cam_mix"].sum(axis=1)
nodes, qw = leggauss(256)
for radius in [0.8, 1.0]:
    # Uniform latent grey-level interval, integrated directly from the camera equation.
    t = 2 * radius * a[:,None] * nodes[None,:]
    z = 2 * ((1+t/2)**gamma[:,None] - 1)
    ez = z @ (qw/2)
    cov = (t*z) @ (qw/2)
    var = (z*z) @ (qw/2) - ez**2
    alpha = cov/var
    beta = -alpha*ez
    print("Gamma interval fraction:", radius, "alpha:", alpha, "beta:", beta)
    err = alpha[:,None]*z + beta[:,None] - t
    print("Latent-coordinate RMS error:", np.sqrt((err*err)@(qw/2)))
    print("RGB standardized offset:", np.linalg.solve(d["cam_gain"][0]*d["cam_mix"],beta))

N = 64
omega = np.pi*np.arange(N)/(N-1)
scale = np.sqrt(2.)*np.ones(N)
scale[[0,-1]] = 1.
def shift_gram(offsets):
    loc = 2*np.arange(N//2)
    ix = loc[None,:] + np.asarray(offsets)[:,None]
    valid = (ix >= 0)&(ix < N)
    U = np.cos(ix[:,:,None]*omega[None,None,:])*scale[None,None,:]
    U *= valid[:,:,None]
    return np.einsum("iqk,jqk->ijk", U,U)/(N//2)
Gy = shift_gram(np.arange(-1,2))
Gx = shift_gram(np.arange(-2,3))
freq_prior = 1/((np.pi/(2*N))**2 + omega[:,None]**2 + omega[None,:]**2)
blur = np.cos(omega[:,None]*np.arange(-5,6)[None,:]) @ d["cam_blur"]
def kernel_gram(power):
    spectral = freq_prior * (blur[:,None]*blur[None,:])**power
    Q = np.einsum("abk,cdl,kl->acbd",Gy,Gx,spectral,optimize=True).reshape(15,15)
    return (Q+Q.T)/2
E, D, A = [kernel_gram(p) for p in [0,1,2]]
unit = np.ones(15)
ad = np.linalg.solve(A,unit)
dc_basis = ad/(unit@ad)
L = np.linalg.solve(A,D)
L += np.outer(dc_basis, unit-unit@L)
K = d["conv1_w"].reshape(32,3,15)
H = np.einsum("ij,ocj->oci",L,K)
Ccolour = .1*np.eye(3)+.9*np.ones((3,3))
def energy(T,Q):
    return np.einsum("oci,ij,odj,cd->o",T,Q,T,Ccolour)
base = K.sum(axis=2)[:,:,None]*dc_basis[None,None,:]
detail = H-base
Et, Eb, Ev = energy(K,E), energy(base,A), energy(detail,A)
normalizer = np.sqrt(np.maximum(Et-Eb,0)/Ev)
Hnorm = base + normalizer[:,None,None]*detail
corr = np.einsum("oci,ij,odj,cd->o",Hnorm,D,K,Ccolour)/np.sqrt(energy(Hnorm,A)*Et)
print("Spatial normal-matrix condition:", np.linalg.cond(A))
print("Energy-preserving detail factors:", np.round(normalizer,4))
print("Spectral kernel alignment:", np.round(corr,4))
print("Original / compensated weight norms:", np.linalg.norm(K),np.linalg.norm(Hnorm))
print("Maximum DC-sum discrepancy:", np.abs(Hnorm.sum(axis=2)-K.sum(axis=2)).max())
np.savez("/work/operator_design.npz", E=E,D=D,A=A,L=L,dc_basis=dc_basis,
         H_ls=H,H_energy=Hnorm,normalizer=normalizer,alignment=corr,
         colour_metric=Ccolour,omega=omega,prior=freq_prior)
