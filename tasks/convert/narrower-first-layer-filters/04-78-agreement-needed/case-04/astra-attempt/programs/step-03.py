# WHY: Estimate a spatial/colour kernel metric solely from folded filter weights.
# The objective equalizes quadratic weight norms; it uses no network behavior.
import numpy as np
from scipy.optimize import least_squares
d = np.load("/work/source_weights.npz")
w = d["conv1_w"].reshape(32,3,15)
N = 128
f = 2*np.pi*np.fft.fftfreq(N)
yy,xx = np.meshgrid(f,f,indexing="ij")
r2 = xx*xx+yy*yy
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta = pos[:,None]-pos[None,:]
# Fixed orthonormal RGB coordinates: luminance, red-blue, green opponent.
U = np.array([[1,1,1],[1,0,-1],[1,-2,1]],float).T
U /= np.linalg.norm(U,axis=0)
def decode(t, blur_fixed=None):
    power, cutoff = t[0], np.exp(t[1])
    blur = np.exp(t[2]) if blur_fixed is None else blur_fixed
    spec = (r2+cutoff**2)**(-power/2)*np.exp(-blur*r2)
    ac = np.fft.ifft2(spec).real
    ac /= ac[0,0]
    S = ac[delta[:,:,0]%N,delta[:,:,1]%N]
    L = np.array([[np.exp(t[3]),0,0],
                  [t[6],np.exp(t[4]),0],
                  [t[7],t[8],np.exp(t[5])]])
    C = U@L@L.T@U.T
    return S,C
def residual(t, blur_fixed=None):
    S,C=decode(t,blur_fixed)
    en=np.einsum("acp,cd,pq,adq->a",w,C,S,w)
    # Weak, explicit regularization prevents poorly determined extremes.
    reg=np.array([(t[0]-2.5)/3., (t[1]-np.log(.06))/5.,
                  (t[2]-np.log(.10))/8., t[6]/1.,t[7]/1.,t[8]/.3])
    return np.r_[np.log(en), .3*reg]
x0=np.array([2.5,np.log(.06),np.log(.10),
             np.log(1.7),np.log(.4),np.log(.15),0.,0.,0.])
lo=np.array([1.2,np.log(.008),np.log(.002),-1.5,-4.,-5.,-1.,-1.,-.5])
hi=np.array([3.8,np.log(.5),np.log(1.),1.5,1.,.5,1.,1.,.5])
results={}
for name,bfixed in [("free",None),("unblurred",0.),("blur_010",.10),("blur_020",.20)]:
    fit=least_squares(lambda t:residual(t,bfixed),x0,bounds=(lo,hi),
                      max_nfev=500,ftol=1e-10,xtol=1e-10,gtol=1e-9)
    S,C=decode(fit.x,bfixed)
    en=np.einsum("acp,cd,pq,adq->a",w,C,S,w)
    print("\n",name,"power",fit.x[0],"cutoff",np.exp(fit.x[1]),
          "blur",np.exp(fit.x[2]) if bfixed is None else bfixed)
    print("Colour metric:\n",np.round(C,4))
    print("Spatial corr1/corr2:", S[7,8],S[7,9])
    print("Log-energy RMS:",np.sqrt(np.mean(np.log(en)**2)))
    print("Energies:",np.round(en,3))
    results[name+"_parameters"]=fit.x
    results[name+"_spatial"]=S
    results[name+"_colour"]=C
np.savez("/work/metric_diagnostics.npz",**results)
