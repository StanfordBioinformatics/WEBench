# WHY: Compute analytic moments of the scalar camera power laws and a
# covariance-preserving affine colour correction. No images are generated and
# no network outputs or activations are used.
import numpy as np
from scipy.special import hyp2f1
from scipy.linalg import lstsq
d=np.load("/work/stationary_operator.npz")
w=np.asarray(W["conv1_w"])
# Average valid-tap proportions for the stated zero-padded, stride-2 conv1.
valid_y=np.array([31,32,32])/32
valid_x=np.array([31,31,32,32,31])/32
valid=valid_y[:,None]*valid_x[None,:]
dc=np.einsum("ochw,hw->oc",w,valid)
coef=lstsq(np.column_stack((-dc,np.ones(32))),np.asarray(W["conv1_b"]))[0]
mu=coef[:3]
A=float(W["cam_gain"][0])*np.asarray(W["cam_mix"])
gamma=np.asarray(W["cam_gamma"])
r=A.sum(1)
Cb=d["Ccol"]*float(d["Q"][7,7])
mu_u=A@mu
Cu=A@Cb@A.T
vu=np.diag(Cu)
pmean=.5+mu_u/(4*r)
pvar=vu/(16*r*r)
concentration=pmean*(1-pmean)/pvar-1
pa=pmean*concentration
pb=(1-pmean)*concentration
assert np.all(pa>0) and np.all(pb>0)
def power_moment(k,shift=0):
    # E[P**shift (1-r+2*r*P)**k], under the stated analytic beta marginal.
    pref=np.ones(3)
    for j in range(shift):
        pref*= (pa+j)/(pa+pb+j)
    return pref*(1-r)**k*hyp2f1(-k,pa+shift,pa+pb+shift,-2*r/(1-r))
m0=power_moment(gamma)
my=2*(m0-1)
var_y=4*(power_moment(2*gamma)-m0*m0)
cov_xy=8*r*(power_moment(gamma,1)-pmean*m0)
slope=cov_xy/vu
nonlinear_var=np.maximum(var_y-slope*slope*vu,0)
rho=Cu/np.sqrt(vu[:,None]*vu[None,:])
# The leading centred curvature term has cross-correlation rho**2.
N_y=np.sqrt(nonlinear_var[:,None]*nonlinear_var[None,:])*(rho*rho)
L=np.diag(slope)@A
M0=np.linalg.inv(L)
N_x=M0@N_y@M0.T
def sympower(M,p):
    ev,U=np.linalg.eigh((M+M.T)/2)
    assert ev.min()>0
    return (U*(ev**p))@U.T
Croot=sympower(Cb,.5)
Cinv=sympower(Cb,-.5)
noise_white=Cinv@N_x@Cinv
# Half-inverse covariance correction retains the assumed source colour variance.
colour_adjust=Croot@sympower(np.eye(3)+noise_white,-.5)@Cinv
M=colour_adjust@M0
Cy=L@Cb@L.T+N_y
print("Weight-derived RGB centre",mu,"pixel centre",.5+.25*mu,
      "common folded beta",coef[3])
print("Photometric beta marginal shapes",pa,pb)
print("Camera standardized means",my)
print("Power-law linear coefficients",slope)
print("Power-law nonlinear residual variances",nonlinear_var)
print("Whitened curvature eigenvalues",np.linalg.eigvalsh(noise_white))
print("Uncorrected affine inverse\n",M0)
print("Covariance-preserving affine inverse\n",M)
print("Affine offset",mu-M@my)
print("Colour covariance identity residual",np.linalg.norm(M@Cy@M.T-Cb))
np.savez("/work/photometric_design.npz",
         mu=mu,my=my,M=M,M0=M0,Cb=Cb,Cu=Cu,Cy=Cy,Ny=N_y,
         slope=slope,pa=pa,pb=pb,valid=valid)
