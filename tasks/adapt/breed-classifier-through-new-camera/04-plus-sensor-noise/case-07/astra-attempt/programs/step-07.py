# WHY: Inspect analytic kernel/noise energies and sensitivity of the weight-only spectral metric; no network behavior is evaluated.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_arrays.npz")
M=np.load("/work/spectral_metric.npz")
R=np.load("/work/inverse_design.npz")
K=D["conv1_w"]; k=K.reshape(32,-1)
w=R["kernel"].reshape(32,-1)
en=np.einsum("oi,ij,oj->o",w,R["Cyy"],w)
ne=np.sum(w.reshape(32,3,15)**2*R["noise"][None,:,None],axis=(1,2))
print("Sensor noise fraction of corrected kernel energy:",np.round(ne/en,3))
print("Full equal-energy conv1 biases:",
      np.round(D["conv1_b"]+K.sum(axis=(2,3))@R["source_mean"]
       -(R["kernel"]/R["alignment"][:,None,None,None]).sum(axis=(2,3))@R["camera_mean"],3))
print("Source luminance kernels (selected):")
for i in [0,2,6,23,27,31]:
    print(i,np.round(K[i].sum(axis=0)/np.sqrt(3),3))
# Sensitivity: alternate analytic spectral families, with the same norm-only objective.
N=128
f=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(f,f,indexing="ij")
d=4*np.sin(yy/2)**2+4*np.sin(xx/2)**2
omega2=yy*yy+xx*xx
basis=M["basis"]
power=np.abs(np.einsum("ac,ocxy->oaxy",basis,np.fft.fft2(K,s=(N,N))))**2
for family in ["continuous","resampling"]:
    def energy(p):
        al,extra,lr1,lr2,sig=p
        rad=omega2 if family=="continuous" else d
        S=(.08**2+rad)**(-al/2)*np.exp(-sig*rad); S/=S.mean()
        C=(.08**2+rad)**(-(al+extra)/2)*np.exp(-sig*rad); C/=C.mean()
        e=(power[:,0]*S).mean(axis=(1,2))
        e+=np.exp(lr1)*(power[:,1]*C).mean(axis=(1,2))
        e+=np.exp(lr2)*(power[:,2]*C).mean(axis=(1,2))
        return e
    def residual(p):
        z=np.log(energy(p))
        return np.r_[z-z.mean(),.15*(p[0]-2.6),.15*(p[1]-.4),
                     .1*(p[2]-np.log(.035)),.1*(p[3]-np.log(.06)),.2*(p[4]-.12)]
    fit=least_squares(residual,[2.8,.3,np.log(.012),np.log(.05),.1],
         bounds=([1.8,0,np.log(.005),np.log(.005),0],
                 [4,1.5,np.log(.3),np.log(.3),.8]),
         loss="soft_l1",f_scale=.3)
    print(family,"parameters",np.round(fit.x,4),
          "log energy std",np.std(np.log(energy(fit.x))))
