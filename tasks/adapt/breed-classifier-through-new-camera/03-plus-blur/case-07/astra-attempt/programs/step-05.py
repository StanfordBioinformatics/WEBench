# WHY: Measure weight-domain inverse-filter stability and analytic camera-response remainder.
import numpy as np
from numpy.polynomial.legendre import leggauss
D=np.load('/work/source_arrays.npz')
S=np.load('/work/blur_operator_analysis.npz')
G,H,Q=[S[k] for k in ['G','H','Q']]
ridge=1e-3
one=np.ones(15)
L=G+ridge*np.eye(15)
T=np.linalg.solve(L,H+ridge*np.eye(15))
z=np.linalg.solve(L,one)
T+=np.outer(z,one-one@T)/(one@z)
w=D['conv1_w'].reshape(32,3,15)
v=w@T.T
C=0.9*np.ones((3,3))+0.1*np.eye(3)
def en(a,M,b):
    return np.einsum('oci,cd,ij,odj->o',a,C,M,b)
a=en(w,Q,w); b=en(v,G,v); cross=en(v,H,w)
print("Filter; effective/source norm; operator cosine; relative error")
for j in range(32):
    print(j, round(np.sqrt(b[j]/a[j]),3),
          round(cross[j]/np.sqrt(a[j]*b[j]),3),
          round(np.sqrt(max(0,a[j]+b[j]-2*cross[j])/a[j]),3))
print("Aggregate with correlated-colour metric:",
      "norm ratio", np.sqrt(b.sum()/a.sum()),
      "error", np.sqrt((a+b-2*cross).sum()/a.sum()))
print("Spatial inverse map singular values:",np.linalg.svd(T,compute_uv=False))
A=D['cam_gain'][0]*D['cam_mix']; s=A.sum(1); g=D['cam_gamma']
# Quadrature integrates the stated scalar camera equation over its domain.
# It never supplies an image to a network.
t,wt=leggauss(128)
for label,density in [('uniform',np.ones_like(t)),
                      ('midtone-weighted',1-t*t)]:
    mass=wt*density
    mass/=mass.sum()
    f=2*((1+s[:,None]*t)**g[:,None]-1)
    c0=f@mass
    c1=(f@(mass*t))/np.dot(mass,t*t)
    scale=2*s/c1
    off=-scale*c0
    rem=scale[:,None]*(f-c0[:,None]-c1[:,None]*t)
    cov=(rem*mass)@rem.T
    print(label, "scale",scale,"offset",off)
    print("  inverse-camera scalar remainder RMS",np.sqrt(np.diag(cov)))
    print("  photograph-space remainder covariance:\n",
          np.linalg.solve(A,cov)@np.linalg.inv(A).T)
np.savez('/work/regularized_spatial_inverse.npz',T=T,G=G,H=H,Q=Q)
