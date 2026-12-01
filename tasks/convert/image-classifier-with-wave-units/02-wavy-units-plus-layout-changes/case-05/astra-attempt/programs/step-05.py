# WHY: Derive Snake coefficients from the analytic Fourier series and enforce its linear identity using weights-only algebra.
import numpy as np
from itertools import product
n = np.arange(1,16,2,dtype=float)
signs = np.array(list(product([-1.,1.],repeat=8)))
slopes = (2/np.pi)*(signs/n).sum(1)
idx = np.argmin(np.abs(slopes-.5))
sgn = signs[idx]
a = sgn*np.pi*n/2
c = 4/(np.pi**2*n**2)
residual = .5 - c@a
dc = residual*a/(a@a)
c += dc
d = .25-.5*c.sum()
print("frequency signs:",sgn)
print("uncorrected slope:",slopes[idx],"coefficient correction:",dc)
print("corrected slope:",c@a,"d:",d,"c:",c)
# Scalar Fourier remainder analysis, not an image/network evaluation.
x = np.linspace(-1,1,200001)
err = .25 - .5*np.cos(2*x[:,None]*a)@c - .5*np.abs(x)
print("normalized scalar remainder min/max/RMS:",err.min(),err.max(),np.sqrt(np.mean(err**2)))
np.savez("/work/fourier_design.npz", a=a, c=c, d=d, error_bound=np.max(np.abs(err)))
