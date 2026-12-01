# WHY: Integrate the specified camera equations under a bounded, weight-derived intensity prior; no network is evaluated.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load("/work/source_arrays.npz")
M=np.load("/work/metric_refined.npz")
A=D["cam_gain"][0]*D["cam_mix"]
colors=M["colors"]; coeff=M["coefficients"]; scales=M["scales"]
Cs=np.einsum("ks,kij->sij",coeff,colors)
N=64
ii=np.arange(N)
B=np.zeros((N,N))
for i in range(N):
    for off,tap in zip(range(-5,6),D["cam_blur"]):
        j=i+off
        if j<0: j=-j
        if j>=N: j=2*N-2-j
        B[i,j]+=tap
K=[]
blur_variance_factors=[]
for s in scales:
    T=np.eye(N) if s==0 else np.exp(-(ii[:,None]-ii[None,:])**2/(2*s*s))
    K.append(T)
    blur_variance_factors.append(np.trace(B@T@B.T)/N)
Cblur=sum(C*t*t for C,t in zip(Cs,blur_variance_factors))
mean_u=.5+A@M["mean"]/4
var_u=np.diag(A@Cblur@A.T)/16
lo=.5-A.sum(1)/2
hi=.5+A.sum(1)/2
en,ew=roots_hermitenorm(48)
ew=ew/ew.sum()
mean_y=[]; gain=[]; curve_var=[]; noise_var=[]; beta_params=[]
for c in range(3):
    m=(mean_u[c]-lo[c])/(hi[c]-lo[c])
    v=var_u[c]/(hi[c]-lo[c])**2
    concentration=m*(1-m)/v-1
    a=m*concentration; b=(1-m)*concentration
    assert a>0 and b>0
    beta_params.append((a,b))
    t,tw=roots_jacobi(192,b-1,a-1)
    tw=tw/tw.sum()
    u=lo[c]+(hi[c]-lo[c])*(t+1)/2
    sigma=np.sqrt(D["cam_noise"][0]**2+D["cam_noise"][1]**2*u)
    v_sensor=np.clip(u[:,None]+sigma[:,None]*en[None,:],0,1)
    response=4*(.5*(2*v_sensor)**D["cam_gamma"][c]-.5)
    conditional_mean=response@ew
    conditional_var=(response**2)@ew-conditional_mean**2
    ym=tw@conditional_mean
    kg=(tw@((u-mean_u[c])*conditional_mean))/(4*var_u[c])
    cv=tw@((conditional_mean-ym)**2)-kg**2*16*var_u[c]
    nv=tw@conditional_var
    mean_y.append(ym); gain.append(kg); curve_var.append(max(cv,0)); noise_var.append(nv)
mean_y=np.array(mean_y); gain=np.array(gain)
curve_var=np.array(curve_var); noise_var=np.array(noise_var)
print("Sensor mean:",mean_u,"standard deviation:",np.sqrt(var_u))
print("Bounded prior beta parameters:",beta_params)
print("Camera standardized mean:",mean_y)
print("Effective forward gains:",gain)
print("Nonlinear-residual standard deviations:",np.sqrt(curve_var))
print("Sensor-noise standard deviations after response:",np.sqrt(noise_var))
print("Inverse effective color matrix:\n",np.linalg.inv(np.diag(gain)@A))
np.savez("/work/camera_moments.npz",mean_y=mean_y,gain=gain,
         curve_var=curve_var,noise_var=noise_var,mean_u=mean_u,var_u=var_u,
         colors_by_scale=Cs,blur_matrix=B,spatial_kernels=np.array(K),
         beta_parameters=np.array(beta_params))
