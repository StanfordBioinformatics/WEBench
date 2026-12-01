# WHY: Derive an affine camera inverse from analytic power-law moments,
# then fold it into conv1. No images or network evaluations are used.
import numpy as np
from scipy.special import hyp2f1
d = np.load("/work/source_arrays.npz")
stats = np.load("/work/weight_moments.npz")
A = float(d["cam_gain"][0]) * d["cam_mix"]
gamma = d["cam_gamma"]
r = A.sum(axis=1)
mu = A @ stats["mean"]
var = np.diag(A @ stats["covariance"] @ A.T)

# A continuous beta model on the physically attainable scalar range.
# Its parameters are determined by the weight-derived first two moments.
qmean = .5 + mu/(4*r)
qvar = var/(16*r*r)
concentration = qmean*(1-qmean)/qvar - 1
alpha = qmean*concentration
beta = (1-qmean)*concentration
assert np.all(alpha>0) and np.all(beta>0)
# For s=1+z/2=(1-r)+2*r*q:
# E[s**h]=(1-r)**h * 2F1(-h, alpha; alpha+beta; -2*r/(1-r)).
def power_moment(h):
    return (1-r)**h * hyp2f1(-h, alpha, alpha+beta, -2*r/(1-r))
m = power_moment(gamma)
m2 = power_moment(2*gamma)
camera_mean = 2*(m-1)
camera_var = 4*(m2-m*m)
scale = np.sqrt(var/camera_var)
offset = mu-scale*camera_mean
# x_original ≈ C @ x_camera + shift.
C = np.linalg.solve(A, np.diag(scale))
shift = np.linalg.solve(A, offset)
print("beta parameters", np.column_stack((alpha,beta)))
print("mixed-input mean/std", mu, np.sqrt(var))
print("camera mean/std", camera_mean, np.sqrt(camera_var))
print("inverse response scales",scale)
print("inverse response offsets",offset)
print("input correction matrix\n",C)
print("input correction offset",shift)

names = [k for k in d.files if not k.startswith("cam_")]
answer = {k: np.array(d[k],dtype=np.float64) for k in names}
answer["conv1_w"] = np.einsum("ockl,cd->odkl",d["conv1_w"],C)
answer["conv1_b"] = d["conv1_b"] + np.einsum("ockl,c->o",d["conv1_w"],shift)
np.savez("/work/answer.npz", **answer)
np.savez("/work/final_camera_correction.npz", C=C, shift=shift,
         scale=scale, offset=offset, alpha=alpha, beta=beta,
         source_mean=stats["mean"], source_covariance=stats["covariance"])
print("saved /work/answer.npz")
print("unchanged tensors", [k for k in names if np.array_equal(answer[k],d[k])])
print("largest absolute submitted entry", max(np.max(np.abs(v)) for v in answer.values()))
