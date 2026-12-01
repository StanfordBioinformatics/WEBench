# WHY: Derive an affine camera correction from analytic moments of bounded
# scalar distributions, using normalization statistics inferred from weights.
# No examples or network evaluations are used.
import numpy as np
from scipy.special import hyp2f1
from scipy.optimize import minimize_scalar
D = np.load("/work/source_arrays.npz")
Q = np.load("/work/weight_statistics.npz")
M = D["cam_mix"] * D["cam_gain"][0]
gam = D["cam_gamma"]
mu = Q["mean"]
C = Q["covariance"]
s = M.sum(axis=1)
lo, hi = (1-s)/2, (1+s)/2
mean_u = .5 + M@mu/4
cov_u = M@C@M.T/16
var_u = np.diag(cov_u)
mt = (mean_u-lo)/s
vt = var_u/s**2
concentration = mt*(1-mt)/vt-1
alpha, beta = mt*concentration, (1-mt)*concentration
assert np.all(alpha>0) and np.all(beta>0)

def power_moment(r):
    return lo**r * hyp2f1(-r,alpha,alpha+beta,-s/lo)

mean_y = .5*2**gam*power_moment(gam)
second_y = .25*2**(2*gam)*power_moment(2*gam)
var_y = second_y-mean_y**2
slope = np.sqrt(var_u/var_y)
intercept = mean_u-slope*mean_y
A = np.linalg.inv(M) @ np.diag(slope)
c = np.linalg.solve(M,4*(.5*slope+intercept-.5))
print("Camera-linear mean:",mean_u)
print("Camera-linear standard deviation:",np.sqrt(var_u))
print("Beta shape parameters:",alpha,beta)
print("Analytic camera-output mean:",mean_y)
print("Analytic camera-output standard deviation:",np.sqrt(var_y))
print("Response inverse slopes:",slope)
print("Response inverse intercepts:",intercept)
print("Standardized affine matrix:\n",A)
print("Standardized affine offset:",c)

cross_uy = .5*2**gam*power_moment(gam+1)-mean_u*mean_y
err_var = var_u+slope*slope*var_y-2*slope*cross_uy
print("Scalar reconstruction RMS:",np.sqrt(np.maximum(err_var,0)))
for j in range(3):
    def err(u):
        return slope[j]*.5*(2*u)**gam[j]+intercept[j]-u
    r = minimize_scalar(lambda u:-err(u),bounds=(lo[j],hi[j]),method="bounded")
    print("channel",j,"error range:",
          min(err(lo[j]),err(hi[j])),err(r.x))
np.savez("/work/camera_affine.npz",A=A,c=c,slope=slope,intercept=intercept,
         mean_u=mean_u,cov_u=cov_u,mean_y=mean_y,var_y=var_y,
         alpha=alpha,beta=beta)
