# WHY: Analyze camera-response curvature moments and derive a regularized
# analytic color inverse. This uses camera equations and weight-derived priors only.
import numpy as np
from scipy.special import hyp2f1
z=np.load("/work/original.npz"); p=np.load("/work/weight_prior.npz")
photo=np.load("/work/photometric_inverse.npz")
M=z["cam_gain"][0]*z["cam_mix"]; gam=z["cam_gamma"]
C=p["color_cov"]*float(p["blurvar"]); mu=p["mean"]
r=M.sum(1); alpha=photo["alpha"]; beta=photo["beta"]
def ep(power):
    return (1+r)**power*hyp2f1(-power,beta,alpha+beta,2*r/(1+r))
Ey=photo["mean_camera"]
Vy=4*(ep(2*gam)-ep(gam)**2)
Vlatent=M@C@M.T
forward=1/photo["gamma_slope"]
linear_var=forward**2*np.diag(Vlatent)
residual=np.maximum(Vy-linear_var,0)
corr=Vlatent/np.sqrt(np.outer(np.diag(Vlatent),np.diag(Vlatent)))
N=np.sqrt(np.outer(residual,residual))*corr**2
J=np.diag(forward)@M
A=C@J.T@np.linalg.inv(J@C@J.T+N)
d=mu-A@Ey
print("camera variance",Vy)
print("curvature residual variance",residual)
print("fraction curvature",residual/Vy)
print("curvature covariance",N)
print("regularized inverse matrix",A,"offset",d,sep="\n")
print("linear photo-space map A J",A@J)
print("color coefficient error covariance",C-C@J.T@np.linalg.solve(J@C@J.T+N,J@C))
np.savez("/work/regularized_color_inverse.npz",matrix=A,offset=d,noise=N,
         jacobian=J,mean_camera=Ey,residual_variance=residual)
