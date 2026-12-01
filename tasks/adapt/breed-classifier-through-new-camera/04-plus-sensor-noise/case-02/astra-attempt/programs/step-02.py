# WHY: Analyze only weight/bias relationships and filter quadratic forms.
# Folded batch normalization motivates a common-scale prior; no images,
# network outputs, or hidden activations are computed.
import numpy as np
from scipy.optimize import least_squares
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names=[k for k in W if not k.startswith("cam_")]
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k],dtype=np.float64) for k in names})
np.savez("/work/camera_arrays.npz", **{k:np.asarray(W[k],dtype=np.float64) for k in W if k.startswith("cam_")})
K=np.asarray(W["conv1_w"])
G=K.sum((2,3))
b=np.asarray(W["conv1_b"])
D=np.column_stack([-G,np.ones(32)])
coef=np.linalg.lstsq(D,b,rcond=None)[0]
print("Bias/weight LS: RGB standardization center and common offset:",coef)
print("RGB intensity center:",.5+.25*coef[:3])
print("Residual std:",np.std(b-D@coef), "residuals:",b-D@coef)
print("No common offset:", np.linalg.lstsq(-G,b,rcond=None)[0])

N=256
freq=2*np.pi*np.fft.fftfreq(N)
lam=4*np.sin(freq[:,None]/2)**2+4*np.sin(freq[None,:]/2)**2
pos=np.array([(i,j) for i in range(3) for j in range(5)])
dy=pos[:,0,None]-pos[None,:,0]
dx=pos[:,1,None]-pos[None,:,1]
F=K.reshape(32,3,15)
for alpha in [1.8,2.,2.2,2.4,2.6,2.8]:
    spec=((2*np.pi/128)**2+lam)**(-alpha/2)
    ac=np.fft.ifft2(spec).real
    ac/=ac[0,0]
    R=ac[dy%N,dx%N]
    for rho in [.7,.8,.9,.95]:
        C=(1-rho)*np.eye(3)+rho*np.ones((3,3))
        Q=np.einsum("ica,cd,ab,idb->i",F,C,R,F)
        print("alpha/rho",alpha,rho,"lag1",round(ac[0,1],3),
              "median norm",round(np.sqrt(np.median(Q)),3),
              "log norm spread",round(np.std(.5*np.log(Q)),3))
np.savez("/work/weight_geometry.npz",mu=coef[:3],beta=coef[3],bias_residual=b-D@coef)
