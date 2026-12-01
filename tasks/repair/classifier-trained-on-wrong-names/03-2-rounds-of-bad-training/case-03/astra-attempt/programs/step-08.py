# WHY: Estimate the residual weight-noise scale and construct a noise-shrunk inverse label-merge transformation.
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
z=np.load('/work/source_weights.npz'); p=np.load('/work/provisional_design.npz')
t=np.load('/work/transport_geometry.npz')
A=z['fc1_w']; X=t['X']; C=t['C']; H=t['H']
Cc=C-C.mean(1,keepdims=True)
Qx=np.linalg.qr(X.T,mode='reduced')[0]
Ac=A-A.mean(1,keepdims=True)
R=Ac-Qx@(Qx.T@Ac)
s=np.linalg.svd(R,compute_uv=False)[:117]
ratio=117/127
lo=(1-np.sqrt(ratio))**2; hi=(1+np.sqrt(ratio))**2
def density(x):
    return np.sqrt(max(0,(hi-x)*(x-lo)))/(2*np.pi*ratio*x)
med=brentq(lambda x:quad(density,lo,x,epsabs=1e-10)[0]-.5,lo+1e-10,hi-1e-10)
sigma=float(np.median(s)/np.sqrt(127*med))
sigma_fro=float(np.linalg.norm(R)/np.sqrt(117*127))
G=X@X.T
Cov=Cc@Cc.T
N=127*sigma**2*np.linalg.inv(G)
S=(Cov-N); S=(S+S.T)/2
ev,vec=np.linalg.eigh(S)
Spos=(vec*np.maximum(ev,0))@vec.T
# Gaussian weight-space posterior: retain only the estimated learned component.
Signal=Spos@np.linalg.solve(Spos+N,Cc)
maptg=np.sqrt(3)*H.T
num=np.sum((Cov-N)[:3,9:]*maptg)
den=3*np.trace((Cov-N)[9:,9:])
eta_raw=float(num/den)
var_num=(np.trace(maptg@Cov[9:,9:]@maptg.T@Cov[:3,:3])
         +np.trace((maptg@Cov[9:,:3])@(maptg@Cov[9:,:3])))/127
eta_se=float(np.sqrt(max(var_num,0))/den)
# Small reliability shrinkage of the covariance-derived transport estimate.
eta=eta_raw*max(0,1-(eta_se/eta_raw)**2)
dC=np.zeros_like(C)
dC[:9]=eta/(1-eta)*Signal[:9]
dC[:3]-=eta/(1-eta)*maptg@Signal[9:]
dC[:3]-=C[:3].mean(1,keepdims=True)
Anew=A+X.T@dC
np.set_printoptions(precision=6,linewidth=180,suppress=True)
print("noise sigma, median-based / Frobenius-based:",sigma,sigma_fro)
print("signal covariance eigenvalues:",ev)
print("transport eta, approximate weight-moment SE:",eta_raw,eta_se)
print("reliability-shrunk eta:",eta)
print("posterior signal energy fractions:",
      np.sum(Signal**2,axis=1)/np.sum(Cc**2,axis=1))
print("final fc1 weight change norm:",np.linalg.norm(Anew-A))
print("distance from offset-only provisional fc1:",np.linalg.norm(Anew-p['A']))
print("final fc1 singular values:",np.linalg.svd(Anew,compute_uv=False)[:12])
print("final fc1 rowmean mean/std:",Anew.mean(),Anew.mean(1).std())
print("fc1 correction singular values:",np.linalg.svd(Anew-A,compute_uv=False)[:14])
np.savez('/work/final_design.npz',A=Anew,b=p['b'],B=p['B'],c=p['c'],
         X=X,dC=dC,gamma=p['gamma'],q=p['q'],v=p['v'],
         sigma=sigma,eta=eta,eta_raw=eta_raw,eta_se=eta_se)
