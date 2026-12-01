# WHY: Compute closed-form affine approximations of the scalar camera inverse and their domain error bounds.
import numpy as np
from scipy.optimize import brentq
d = np.load("/work/camera_analysis.npz")
A, gam = d["A"], d["gamma"]
s = A.sum(axis=1)
def moment(q):
    return ((1+s)**(q+1)-(1-s)**(q+1))/(2*s*(q+1))
mu = moment(gam)
m = (moment(gam+1)-mu)/(moment(2*gam)-mu*mu)
b = -2*m*(mu-1)
tlo, thi = d["lo"], d["hi"]
tc = 2*((m*gam)**(gam/(1-gam))-1)
inverse = lambda t: 2*((1+t/2)**(1/gam)-1)
errs = np.stack((m*tlo+b+2*s, m*thi+b-2*s,
                 m*tc+b-inverse(tc)))
var_x = 4*s*s/3
var_t = 4*(moment(2*gam)-mu*mu)
cov = 4*(moment(gam+1)-mu)
mse = var_x-2*m*cov+m*m*var_t
mm, bm = d["minimax_slope"], d["minimax_offset"]
mse_minimax = var_x-2*mm*cov+mm*mm*var_t + (2*mm*(mu-1)+bm)**2
print("uniform pre-response slopes", m)
print("uniform pre-response offsets", b)
print("RGB standardized offsets", np.linalg.solve(A,b))
print("scalar errors at low, high, interior extremum:\n", errs)
print("scalar inverse RMS errors", np.sqrt(mse))
print("minimax scalar inverse RMS errors", np.sqrt(mse_minimax))
print("camera-equation-only neutral-color reconstruction:")
for p in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
    t = 2*((1+s*(2*p-1))**gam-1)
    reconstructed = .5 + np.linalg.solve(A, m*t+b)/4
    reconstructed_mm = .5 + np.linalg.solve(A, mm*t+bm)/4
    print(p, "integrated-error", np.round(reconstructed,5),
          "uniform-error", np.round(reconstructed_mm,5))
np.savez("/work/affine_inverse.npz", slope=m, offset=b, A=A,
         gamma=gam, scalar_mse=mse)
