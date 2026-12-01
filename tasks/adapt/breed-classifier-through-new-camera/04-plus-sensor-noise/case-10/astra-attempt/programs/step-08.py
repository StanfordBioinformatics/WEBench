# WHY: Numerically integrate only the stated camera equations to obtain an affine operator and residual covariance.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load("/work/source_weights.npz")
F=np.load("/work/final_metric.npz")
Sigma,mu,spec=F["Sigma"],F["center"],F["spectrum"]
M=D["cam_gain"][0]*D["cam_mix"]
N=spec.shape[0]
freq=2*np.pi*np.fft.fftfreq(N)
taps=np.arange(-5,6)
B1=np.cos(freq[:,None]*taps[None,:])@D["cam_blur"]
B2=B1[:,None]*B1[None,:]
Rb=np.fft.ifft2(spec*B2).real
Rbb=np.fft.ifft2(spec*B2**2).real
u_mean=.5+.25*M@mu
Ucov=M@Sigma@M.T
u_var=np.diag(Ucov)*Rbb[0,0]/16
rows=M.sum(axis=1)
lo,hi=.5-.5*rows,.5+.5*rows
g=D["cam_gamma"]
n0,n1=D["cam_noise"]
en,ew=roots_hermitenorm(32)
ew=ew/ew.sum()
slopes=[]; zmeans=[]; curvature=[]; noise=[]; betas=[]
for c in range(3):
    m=(u_mean[c]-lo[c])/(hi[c]-lo[c])
    v=u_var[c]/(hi[c]-lo[c])**2
    concentration=m*(1-m)/v-1
    aa,bb=m*concentration,(1-m)*concentration
    assert aa>0 and bb>0
    nodes,weights=roots_jacobi(160,bb-1,aa-1)
    weights=weights/weights.sum()
    u=lo[c]+(nodes+1)*.5*(hi[c]-lo[c])
    sd=np.sqrt(n0*n0+n1*n1*u)
    sensor=np.clip(u[:,None]+sd[:,None]*en[None,:],0,1)
    response=.5*(2*sensor)**g[c]
    cond_mean=response@ew
    cond_second=(response**2)@ew
    mean_y=weights@cond_mean
    a=np.dot(weights,(u-u_mean[c])*(cond_mean-mean_y))/u_var[c]
    curved_var=np.dot(weights,(cond_mean-mean_y)**2)-a*a*u_var[c]
    sensor_var=np.dot(weights,cond_second-cond_mean**2)
    slopes.append(a)
    zmeans.append(4*mean_y-2)
    curvature.append(16*max(curved_var,0))
    noise.append(16*max(sensor_var,0))
    betas.append([aa,bb])
slopes,zmeans,curvature,noise=map(np.array,(slopes,zmeans,curvature,noise))
corr=Ucov/np.sqrt(np.outer(np.diag(Ucov),np.diag(Ucov)))
Gamma=np.sqrt(np.outer(curvature,curvature))*corr**2
P=slopes[:,None]*M
print("blur covariance factor:",Rbb[0,0])
print("pre-response means:",u_mean)
print("pre-response standard deviations:",np.sqrt(u_var))
print("bounded beta parameters:\n",np.array(betas))
print("effective response slopes:",slopes)
print("standardized camera means:",zmeans)
print("standardized curvature variances:",curvature)
print("standardized sensor variances:",noise)
print("effective camera matrix:\n",P)
np.savez("/work/camera_operator.npz",P=P,zmean=zmeans,
         slope=slopes,curvature_cov=Gamma,noise_var=noise,
         Rb=Rb,Rbb=Rbb,u_mean=u_mean,u_var=u_var,
         beta=np.array(betas),curvature_var=curvature)
