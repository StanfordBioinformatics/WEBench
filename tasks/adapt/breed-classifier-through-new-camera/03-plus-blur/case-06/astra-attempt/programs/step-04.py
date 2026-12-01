# WHY: Infer a spectral metric by equalizing norms of supplied folded weights, not by fitting network behavior.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz"); w=z["conv1_w"]
n=128; f=2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=4*np.sin(fy/2)**2+4*np.sin(fx/2)**2
F=np.fft.fft2(w,s=(n,n),axes=(-2,-1))
# Fourier power of the supplied kernels in neutral and chromatic directions.
Pl=np.abs(F.sum(1))**2
Pc=np.sum(abs(F)**2,axis=1)-Pl/3
def energies(par,cut):
    vl,vc,al,ac=np.exp(par[0]),np.exp(par[1]),par[2],par[3]
    S1=(cut**2+r2)**(-al); S1/=S1.sum()
    S2=(cut**2+r2)**(-ac); S2/=S2.sum()
    return vl*np.sum(Pl*S1,axis=(1,2))+vc*np.sum(Pc*S2,axis=(1,2))
results=[]
for cut in (.05,.1,.2,.3):
    sol=least_squares(lambda p:np.log(energies(p,cut)),
         np.array([0.,-2.5,1.1,1.4]),
         bounds=([-4,-7,.5,.5],[3,2,2.5,2.8]),
         max_nfev=300)
    p=sol.x; e=energies(p,cut)
    print("cut",cut,"luminance variance",np.exp(p[0]),"chromatic variance",np.exp(p[1]),
          "powers",p[2:],"log-energy RMS",np.sqrt(np.mean(np.log(e)**2)),
          "energy range",e.min(),e.max())
    results.append(np.r_[cut,p,np.sqrt(np.mean(np.log(e)**2))])
np.save("/work/spectral_weight_diagnostics.npy",np.array(results))
