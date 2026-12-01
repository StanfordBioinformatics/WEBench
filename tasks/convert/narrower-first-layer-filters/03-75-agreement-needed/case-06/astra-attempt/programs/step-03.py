# WHY: Compare analytic frequency-weighted filter norms using weights only.
# No images, network outputs, or activations are computed.
import numpy as np
from scipy.optimize import least_squares
w = np.asarray(W["conv1_w"],dtype=float).reshape(32,3,15)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta = coords[:,None,:]-coords[None,:,:]
N=256
freq=2*np.pi*np.fft.fftfreq(N)
r2=freq[:,None]**2+freq[None,:]**2

def spatial_metric(alpha, blur, cutoff=0.06):
    spectrum=(r2+cutoff**2)**(-alpha/2)*np.exp(-blur**2*r2)
    cov=np.fft.ifft2(spectrum).real
    cov/=cov[0,0]
    return cov[delta[:,:,0]%N,delta[:,:,1]%N]

def chol(t):
    return np.array([[np.exp(t[0]),0,0],
                     [t[1],np.exp(t[2]),0],
                     [t[3],t[4],np.exp(t[5])]])
Cinit=np.full((3,3),0.9);np.fill_diagonal(Cinit,1.0)
L=np.linalg.cholesky(Cinit)
t0=np.array([np.log(L[0,0]),L[1,0],np.log(L[1,1]),L[2,0],L[2,1],np.log(L[2,2])])
results=[]
for blur in [0.0,0.3,0.5,0.7]:
    for alpha in [1.4,1.7,2.0,2.3,2.6,2.9,3.2]:
        K=spatial_metric(alpha,blur)
        gram=np.einsum("oci,ij,odj->ocd",w,K,w)
        def residual(t):
            L=chol(t); C=L@L.T
            return np.log(np.einsum("ocd,cd->o",gram,C))
        fit=least_squares(residual,t0,max_nfev=120,loss="soft_l1",f_scale=0.25)
        C=chol(fit.x)@chol(fit.x).T
        err=residual(fit.x)
        results.append((np.sqrt(np.mean(err**2)),alpha,blur,C,K,err))
for rms,alpha,blur,C,K,err in sorted(results,key=lambda z:z[0])[:14]:
    corr=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
    print("norm-log RMS %.4f alpha %.2f blur %.2f neighbor %.4f" %
          (rms,alpha,blur,K[7,8]))
    print("RGB standard scales",np.sqrt(np.diag(C)),
          "correlations RG,RB,GB",corr[0,1],corr[0,2],corr[1,2])
best=min(results,key=lambda z:z[0])
np.savez("/work/metric_grid.npz",
         scores=np.array([[r[0],r[1],r[2]] for r in results]),
         covariances=np.array([r[3] for r in results]),
         metrics=np.array([r[4] for r in results]),
         norm_residuals=np.array([r[5] for r in results]))
print("Best metric per-filter squared norms:",np.exp(best[5]))
print("Source biases:",W["conv1_b"])
