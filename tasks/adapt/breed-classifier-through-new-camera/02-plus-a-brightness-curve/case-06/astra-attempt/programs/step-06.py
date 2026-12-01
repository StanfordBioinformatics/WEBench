# WHY: Derive an explicit camera-only affine correction from scalar Legendre expansions and the saved weight-derived metric.
import numpy as np
from scipy.integrate import quad
from scipy.special import eval_legendre
D=np.load("/work/source_arrays.npz")
T=np.load("/work/weight_metric.npz")
mu=T["mu"]
C=T["cov"]
M=D["cam_gain"][0]*D["cam_mix"]
gam=D["cam_gamma"]
u=.5+M@(mu-.5)
Cu=M@C@M.T
sd=np.sqrt(np.diag(Cu))
radius=np.sqrt(3)*sd
corr=Cu/np.outer(sd,sd)
corr=np.clip(corr,-1,1)
print("Surrogate scalar u intervals:",u-radius,u+radius)
assert np.all(u-radius>0) and np.all(u+radius<1)
# On the unit sphere in R^3, each scalar projection is uniform on [-1,1].
# The addition identity gives E[P_l(z_i)P_m(z_j)] =
# delta_lm P_l(corr_ij)/(2*l+1).
L=32
coef=np.empty((3,L+1))
for c in range(3):
    for l in range(L+1):
        coef[c,l]=(2*l+1)*.5*quad(
            lambda z: .5*(2*(u[c]+radius[c]*z))**gam[c]*eval_legendre(l,z),
            -1,1,epsabs=2e-13,epsrel=2e-13,limit=150)[0]
linear=coef[:,1]/radius
J=np.diag(linear)@M
R=np.zeros((3,3))
for l in range(2,L+1):
    R+=np.outer(coef[:,l],coef[:,l])*eval_legendre(l,corr)/(2*l+1)
# Closed-form curvature damping: undo the linear camera component after
# suppressing the analytically computed higher-order nuisance covariance.
signal=J@C@J.T
A=np.linalg.solve(signal+R,J@C).T
cstd=4*(mu-.5)-A@(4*(coef[:,0]-.5))
print("Legendre coefficients, degrees 0..5:\n",coef[:,:6])
print("Highest-degree coefficient magnitudes:",np.max(np.abs(coef[:,-4:]),axis=1))
print("Linear camera Jacobian:\n",J)
print("Curvature covariance:\n",R)
print("Affine inverse matrix:\n",A)
print("Standardized affine offset:",cstd)
print("Linear-component retention A*J:\n",A@J)
print("Residual metric SD after correction:",
      np.sqrt(np.maximum(np.diag(C-C@J.T@np.linalg.solve(signal+R,J@C)),0)))
print("Pure linear inversion curvature SD:",
      np.sqrt(np.diag(np.linalg.solve(J,R)@np.linalg.inv(J).T)))
# These are camera-equation calculations only, not network evaluations.
t=np.linspace(0,1,11)
ug=.5+(t[:,None]-.5)*M.sum(axis=1)
yg=.5*(2*ug)**gam
pg=.5+((4*(yg-.5))@A.T+cstd)/4
print("Neutral ramp: t / reconstructed RGB / RGB errors")
print(np.column_stack([t,pg,pg-t[:,None]]))
np.savez("/work/camera_correction.npz",A=A,cstd=cstd,mu=mu,cov=C,
         camera_linear=J,curvature_cov=R,coefficients=coef)
