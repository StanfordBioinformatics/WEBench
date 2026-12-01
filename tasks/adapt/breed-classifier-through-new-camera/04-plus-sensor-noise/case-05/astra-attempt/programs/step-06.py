# WHY: Compute weight-derived reference statistics and analytic power-law coefficients; integrations concern only the camera equations, not a network.
import numpy as np
from scipy.special import roots_jacobi
z=np.load("/work/source_arrays.npz")
st=np.load("/work/weight_statistics.npz")
D=st["dc"]; b=z["conv1_b"]
coef=np.linalg.lstsq(np.column_stack([D,np.ones(32)]),-b,rcond=None)[0]
print("alignment allowing common folded bias:",coef)
print("RGB reference with common bias:",.5+.25*coef[:3])
print("residual RMS:",np.sqrt(np.mean((D@coef[:3]+coef[3]+b)**2)))

# A conservative midpoint between the two weight-only bias alignments.
mu=.5*(st["mu"]+coef[:3])
N=256; w=2*np.pi*np.fft.fftfreq(N)
L=4*np.sin(w[:,None]/2)**2+4*np.sin(w[None,:]/2)**2
Sl=(.05**2+L)**(-1.4)*np.exp(-.25*L); Sl/=Sl.mean()
Sc=(.08**2+L)**(-1.5)*np.exp(-.25*L); Sc/=Sc.mean()
vl,vc=1.219743,.055010
H=np.cos(w[:,None]*np.arange(-5,6)[None,:])@z["cam_blur"]
B=H[:,None]*H[None,:]
Cblur=vl*np.mean(Sl*B**2)*np.ones((3,3))+vc*np.mean(Sc*B**2)*np.eye(3)
A=z["cam_gain"][0]*z["cam_mix"]
qmean=A@mu
qvar=np.diag(A@Cblur@A.T)
r=A.sum(axis=1)
slope=[]; intercept=[]; noise=[]; nonlinear=[]
for c in range(3):
    lo,hi=-2*r[c],2*r[c]
    m=(qmean[c]-lo)/(hi-lo); v=qvar[c]/(hi-lo)**2
    concentration=m*(1-m)/v-1
    alpha,beta=m*concentration,(1-m)*concentration
    nodes,ww=roots_jacobi(160,beta-1,alpha-1)
    ww=ww/ww.sum()
    q=lo+(hi-lo)*(nodes+1)/2
    gam=z["cam_gamma"][c]
    f=2*((1+q/2)**gam-1)
    fprime=gam*(1+q/2)**(gam-1)
    fsecond=gam*(gam-1)/2*(1+q/2)**(gam-2)
    nq=16*(z["cam_noise"][0]**2+z["cam_noise"][1]**2*(.5+.25*q))
    # Second-order sensor-noise correction to the mean camera response.
    fmean=f+.5*fsecond*nq
    m0=ww@fmean
    a=(ww@((q-qmean[c])*fmean))/qvar[c]
    cc=m0-a*qmean[c]
    nn=ww@(fprime*fprime*nq)
    residual=ww@(fmean-a*q-cc)**2
    slope.append(a); intercept.append(cc); noise.append(nn); nonlinear.append(residual)
    print("channel",c,"beta density",alpha,beta,
          "slope/intercept",a,cc,"sensor variance",nn,"nonlinear residual variance",residual)
print("chosen standardized reference",mu,"physical RGB",.5+.25*mu)
print("blurred RGB covariance",Cblur)
print("camera q mean / variance",qmean,qvar)
np.savez("/work/camera_linearization.npz",
         mu=mu, slope=slope, intercept=intercept, noise=noise,
         nonlinear=nonlinear, luma_variance=vl,chroma_variance=vc)
