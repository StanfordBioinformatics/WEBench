# WHY: Infer a centering direction by least squares between source weights and source biases, not from network behavior.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_arrays.npz")
D=z["conv1_w"].sum((2,3))
b=z["conv1_b"]
mu=np.linalg.lstsq(D,-b,rcond=None)[0]
res=b+D@mu
rob=least_squares(lambda m:b+D@m,mu,loss="soft_l1",f_scale=.03).x
print("Weight-derived standardized centering:",mu)
print("Corresponding RGB centering:",.5+.25*mu)
print("Bias RMS, residual RMS:",np.sqrt(np.mean(b*b)),np.sqrt(np.mean(res*res)))
print("Robust centering:",rob)
print("Residuals:",np.round(res,5))
print("Condition number of DC coefficient matrix:",np.linalg.cond(D))
np.savez("/work/centering_heuristic.npz",mu=mu,robust_mu=rob,residual=res)
