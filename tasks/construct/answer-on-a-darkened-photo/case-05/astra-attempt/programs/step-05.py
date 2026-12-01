# WHY: Analyze quadratic forms of first-layer weights against bias-derived scales; no inputs or activations are evaluated.
import numpy as np
from scipy.optimize import least_squares
S=np.load("/work/source_weights.npz")
B=np.load("/work/bias_coordinates.npz")
w=S["conv1_w"].reshape(32,3,15)
a=S["conv1_w"].sum((2,3))
rgb_mean=np.linalg.lstsq(a,-S["conv1_b"],rcond=None)[0]
print("Bias-derived RGB coordinate:",rgb_mean)
print("RGB bias-equation residual:",
      np.linalg.norm(a@rgb_mean+S["conv1_b"])/np.linalg.norm(S["conv1_b"]))
target=2*np.pi*B["anchor1"]**2
pos=np.array([(y,x) for y in range(3) for x in range(5)])
dy=pos[:,None,0]-pos[None,:,0]; dx=pos[:,None,1]-pos[None,:,1]
def matrices(p):
    sy,sx,rho,white=p[:4]
    std=np.exp(p[4:])
    space=(1-white)*np.exp(-.5*((dy/sy)**2+(dx/sx)**2))+white*np.eye(15)
    color=std[:,None]*std[None,:]*(rho*np.ones((3,3))+(1-rho)*np.eye(3))
    return space,color
def residual(p):
    space,color=matrices(p)
    forms=np.einsum("oip,ij,pq,ojq->o",w,color,space,w,optimize=True)
    return np.log(np.maximum(forms,1e-12)/target)
lo=[.5,.5,.5,0,np.log(.4),np.log(.4),np.log(.4)]
hi=[8,8,.999,.15,np.log(1.6),np.log(1.6),np.log(1.6)]
best=None
for ell in [1,2,4]:
    p0=[ell,ell,.9,.02,0,0,0]
    fit=least_squares(residual,p0,bounds=(lo,hi),max_nfev=500,
                      ftol=1e-11,xtol=1e-11,gtol=1e-11)
    if best is None or np.linalg.norm(fit.fun)<np.linalg.norm(best.fun):best=fit
space,color=matrices(best.x)
print("Weight quadratic-form parameters (ell_y,ell_x,rho,white,log_std):",best.x)
print("Color covariance:\n",color)
print("Log quadratic-form RMS residual:",np.sqrt(np.mean(best.fun**2)))
# Formula-only coefficients of the quadratic darkening's affine projection
# under this algebraically inferred Gaussian-coordinate prior.
slope=1+.5*rgb_mean
shift=.25*(np.diag(color)-rgb_mean**2)-1
print("Algebraic darkening slope/shift:",slope,shift)
np.savez("/work/input_geometry.npz",rgb_mean=rgb_mean,space=space,color=color,
         params=best.x,slope=slope,shift=shift,quadratic_form_residual=best.fun)
