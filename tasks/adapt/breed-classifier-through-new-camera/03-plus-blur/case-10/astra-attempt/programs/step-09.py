# WHY: Decompose the stored conv1 biases against DC weight sums to assess an input-mean estimate from folded batch normalisation.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/source_arrays.npz")
S=d["conv1_w"].sum(axis=(2,3))
b=d["conv1_b"]
# Folded bias model: b approximately beta_common - S @ mean_standardized_RGB.
X=np.column_stack([-S,np.ones(32)])
theta=np.linalg.lstsq(X,b,rcond=None)[0]
residual=b-X@theta
cov=np.linalg.inv(X.T@X)*(residual@residual)/(32-4)
print("Mean standardized RGB / common BN offset:",theta)
print("Corresponding mean RGB:",.5+.25*theta[:3])
print("Coefficient standard errors:",np.sqrt(np.diag(cov)))
print("Explained centered bias energy:",1-np.var(residual)/np.var(b))
print("Residual RMS:",np.sqrt(np.mean(residual**2)))
zero_beta=np.linalg.lstsq(-S,b,rcond=None)[0]
robust=least_squares(lambda t:X@t-b,theta,loss="soft_l1",f_scale=.15).x
print("Mean RGB without common offset:",.5+.25*zero_beta)
print("Robust mean RGB:",.5+.25*robust[:3],"robust common offset:",robust[3])
print("Bias residuals:",np.round(residual,3))
np.savez("/work/bias_mean_diagnostic.npz",theta=theta,cov=cov,
         zero_beta=zero_beta,robust=robust,residual=residual)
