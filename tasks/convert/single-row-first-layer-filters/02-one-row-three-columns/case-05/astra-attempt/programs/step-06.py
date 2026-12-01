# WHY: Factor folded bias tensors against convolution weight sums.
# This is least squares between supplied weights, with no inputs or network execution.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
p=np.load("/work/prior_projection.npz")
M=z["conv2_w"].sum(axis=(2,3))
A=np.c_[np.ones(64),-M]
b=z["conv2_b"]
u,s,v=np.linalg.svd(A,full_matrices=False)
coef=np.linalg.lstsq(A,b,rcond=None)[0]
print("Bias-factorisation singular-value range:",s[-1],s[0])
print("Unregularised common offset:",coef[0])
print("Unregularised channel coefficients:",np.round(coef[1:],3))
print("Residual RMS:",np.sqrt(np.mean((A@coef-b)**2)))
# A nonnegative, weakly regularised factorisation is an additional diagnostic.
reg=.15
R=np.c_[np.zeros(32),np.eye(32)]
fit=lsq_linear(np.r_[A,reg*R],np.r_[b,reg*np.full(32,.35)],
               bounds=(np.r_[-2,np.zeros(32)],np.r_[2,np.full(32,2)]))
print("Regularised common offset:",fit.x[0])
print("Regularised channel coefficients:",np.round(fit.x[1:],3))
print("Residual RMS:",np.sqrt(np.mean((A@fit.x-b)**2)))
print("Prior kernel norms:",np.round(np.sqrt(p["vs"]),3))
print("Coefficient/norm correlation:",np.corrcoef(fit.x[1:],np.sqrt(p["vs"]))[0,1])
np.savez("/work/bias_factorisation.npz",coef=coef,regularised=fit.x,residual=A@fit.x-b)
