# WHY: Analyze camera equations and convolutional weight spectra, without evaluating network activations.
import numpy as np
from scipy.special import roots_legendre
D=np.load("/work/original.npz")
A=D["cam_gain"][0]*D["cam_mix"]
gamma=D["cam_gamma"]
blur=D["cam_blur"]
w=D["conv1_w"]
print("camera linear colour map:\n",A)
print("colour singular values:",np.linalg.svd(A,compute_uv=False))
print("blur sigma:",np.sqrt(np.sum(blur*np.arange(-5,6)**2)))
print("u ranges:",np.stack([.5-.5*A.sum(1),.5+.5*A.sum(1)],1))
print("mid-grey standardized noise covariance after colour inversion:\n",
      16*(D["cam_noise"][0]**2+.5*D["cam_noise"][1]**2)*np.linalg.inv(A)@np.linalg.inv(A).T)
print("conv1 DC sums:\n",w.sum((2,3)))
print("conv1 singular values:",np.linalg.svd(w.reshape(32,-1),compute_uv=False))
f=np.linspace(0,np.pi,7)
bh=np.cos(np.outer(f,np.arange(-5,6)))@blur
print("frequency/pi:",f/np.pi)
print("blur frequency response:",bh)
# Analytic affine inverse-response approximation, integrated over scalar response domains.
t,q=roots_legendre(256)
for fraction in (1.,.8,.6):
    radius=.5*A.sum(1)*fraction
    u=.5+radius[:,None]*t
    y=.5*(2*u)**gamma[:,None]
    my=y@(q/2); mu=u@(q/2)
    var=((y-my[:,None])**2)@(q/2)
    cov=((y-my[:,None])*(u-mu[:,None]))@(q/2)
    slope=cov/var
    offset=mu-slope*my
    print("domain fraction",fraction,"inverse slope",slope,
          "u(.5)-.5",.5*slope+offset-.5,
          "rms equation approximation",np.sqrt(((y*slope[:,None]+offset[:,None]-u)**2)@(q/2)))
print("mid-grey inverse slopes:",1/gamma)
