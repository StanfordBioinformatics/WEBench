# WHY: Complete the analytic camera approximation using the fixed spatial/colour metric; inspect resulting coefficients only.
import numpy as np
d = np.load("/work/source_arrays.npz")
s = np.load("/work/operator_design.npz")
N = 64
omega, P = s["omega"], s["prior"]
mode_scale = np.sqrt(2.)*np.ones(N)
mode_scale[[0,-1]] = 1.
modes = np.cos(np.arange(N)[:,None]*omega[None,:])*mode_scale
mode_energy = (modes*modes).mean(axis=0)
blur = np.cos(omega[:,None]*np.arange(-5,6)) @ d["cam_blur"]
v0 = np.einsum("kl,k,l->",P,mode_energy,mode_energy)
vb = np.einsum("kl,k,l,k,l->",P,mode_energy,mode_energy,blur**2,blur**2)
attenuation = vb/v0
Acolour = d["cam_gain"][0]*d["cam_mix"]
C = s["colour_metric"]
a_eff = np.sqrt(attenuation*np.einsum("ci,ij,cj->c",Acolour,C,Acolour))
gamma = d["cam_gamma"]
def power_mean(exponent):
    return ((1+a_eff)**(exponent+1)-(1-a_eff)**(exponent+1))/(2*a_eff*(exponent+1))
m1 = power_mean(gamma)
m2 = power_mean(2*gamma)
mt = power_mean(gamma+1)
alpha = (mt-m1)/(m2-m1*m1)
beta = -2*alpha*(m1-1)
input_linear = np.linalg.solve(Acolour,np.diag(alpha))
input_offset = np.linalg.solve(Acolour,beta)
print("Blur variance ratio in fixed spectral metric:", attenuation)
print("Effective scalar contrast half-ranges:", a_eff)
print("Gamma inverse slopes:", alpha)
print("Gamma inverse offsets:", beta)
print("Standardized RGB affine matrix:\n", input_linear)
print("Standardized RGB affine offset:", input_offset)
print("DC-preserving basis:\n",s["dc_basis"].reshape(3,5))
H = s["H_energy"].reshape(32,3,3,5)
Knew = np.einsum("ochw,cd->odhw",H,input_linear)
valid_y = np.array([31/32,1,1])
valid_x = np.array([31/32,31/32,1,1,31/32])
bias_delta = np.einsum("ochw,c,h,w->o",H,input_offset,valid_y,valid_x)
print("Compensated conv1 weight range:",Knew.min(),Knew.max())
print("Bias correction range:",bias_delta.min(),bias_delta.max())
print("Bias corrections:",np.round(bias_delta,5))
np.savez("/work/camera_affine_design.npz",
         alpha=alpha,beta=beta,input_linear=input_linear,input_offset=input_offset,
         attenuation=attenuation,a_eff=a_eff,bias_delta=bias_delta)
