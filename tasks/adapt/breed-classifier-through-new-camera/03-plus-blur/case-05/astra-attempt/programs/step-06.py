# WHY: Compute camera-response moments analytically from weight-derived moments and bounded beta marginals; no network or image samples are used.
import numpy as np
from scipy.special import hyp2f1
S = np.load("/work/source_arrays.npz")
C = np.load("/work/covariance_analysis.npz")
K = S["conv1_w"]
D = K.sum((2,3))
coef = np.linalg.lstsq(np.column_stack((-D,np.ones(32))),S["conv1_b"],rcond=None)[0]
mu = coef[:3]
Q,ell,alpha = C["Q"],float(C["ell"]),float(C["alpha"])
h = S["cam_blur"]
xy = np.array([(i,j) for i in range(-5,6) for j in range(-5,6)])
hh = np.outer(h,h).ravel()
r = np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
blur_factor = hh @ np.exp(-(r/ell)**alpha) @ hh
M = S["cam_gain"][0]*S["cam_mix"]
g = S["cam_gamma"]
mu_u = .5+.25*M@mu
cov_u = .0625 * blur_factor * M@Q@M.T
lo = .5-.5*M.sum(1)
hi = .5+.5*M.sum(1)
width = hi-lo
mean_t = (mu_u-lo)/width
var_t = np.diag(cov_u)/width**2
concentration = mean_t*(1-mean_t)/var_t-1
aa,bb = mean_t*concentration,(1-mean_t)*concentration
def moment(power):
    return lo**power*hyp2f1(-power,aa,aa+bb,-width/lo)
mean_y = .5*2**g*moment(g)
var_y = .25*2**(2*g)*moment(2*g)-mean_y**2
gain = np.sqrt(np.diag(cov_u)/var_y)
offset = mu_u-gain*mean_y
A = np.linalg.solve(M,np.diag(gain))
d = np.linalg.solve(M,2*gain+4*offset-2)
print("Source standardized mean:",mu)
print("Blur covariance reduction:",blur_factor)
print("Camera pre-response mean:",mu_u)
print("Beta parameters:",aa,bb)
print("Inverse-response gains:",gain)
print("Inverse-response intercepts:",offset)
print("Combined standardized affine matrix:\n",A)
print("Combined standardized affine offset:",d)
print("Tangent gains at operating mean:",1/(g*(2*mu_u)**(g-1)))
np.savez("/work/affine_camera.npz", A=A,d=d,gain=gain,offset=offset,
         mu=mu,Q=Q,ell=ell,alpha=alpha,blur_factor=blur_factor,
         beta_a=aa,beta_b=bb,mu_u=mu_u,cov_u=cov_u,mean_y=mean_y,var_y=var_y)
