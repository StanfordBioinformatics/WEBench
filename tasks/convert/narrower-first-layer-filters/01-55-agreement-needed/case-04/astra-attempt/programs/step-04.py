# WHY: Infer a structured quadratic metric from folded-kernel norms and biases only.
# The optimization targets weight normalization, not outputs, activations, or examples.
import numpy as np
from scipy.optimize import least_squares, nnls
z = np.load("/work/source_weights.npz")
wf = z["conv1_w"].reshape(32,3,15)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta = coords[:,None,:]-coords[None,:,:]
d2 = np.sum(delta**2,axis=2)
centres = np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid = np.all((centres[:,None,:]+coords[None,:,:]>=0) &
               (centres[:,None,:]+coords[None,:,:]<64),axis=2).astype(float)
m = valid.mean(axis=0)
M = valid.T@valid/len(valid)
dc_pad = np.einsum("icp,p->ic",wf,m)
mu_beta = np.linalg.lstsq(np.column_stack([-dc_pad,np.ones(32)]),z["conv1_b"],rcond=None)[0]
mu = mu_beta[:3]
mean_kernel = np.einsum("icp,c->ip",wf,mu)
mean_var = np.einsum("ip,pq,iq->i",mean_kernel,M-np.outer(m,m),mean_kernel)
N=256
freq=2*np.pi*np.fft.fftfreq(N)
r2=freq[:,None]**2+freq[None,:]**2
def make_spatial(alpha,kappa,blur):
    cov=np.fft.ifft2((kappa*kappa+r2)**(-alpha/2)*np.exp(-blur*blur*r2)).real
    cov/=cov[0,0]
    return cov[delta[:,:,0]%N,delta[:,:,1]%N]
def energies(theta,padding):
    alpha,kappa,blur,rho,scale=theta
    S=make_spatial(alpha,kappa,blur)
    G=np.einsum("icp,pq,idq->icd",wf,S*(M if padding else 1),wf,optimize=True)
    e=scale*((1-rho)*np.trace(G,axis1=1,axis2=2)+rho*G.sum(axis=(1,2)))
    return e+(mean_var if padding else 0)
fits=[]
print("Padding-adjusted weight/bias mean model:",mu_beta)
for padding in [False,True]:
    for fixed_blur in [0.,0.3,0.6,0.9]:
        def unpack(t):
            return np.array([t[0],t[1],fixed_blur,t[2],t[3]])
        def residual(t):
            return np.log(energies(unpack(t),padding))
        sol=least_squares(residual,[3.5,.1,.95,1.5],
                          bounds=([1.5,.025,.7,.1],[5.,.8,.995,4.]),
                          max_nfev=150,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        theta=unpack(sol.x)
        S=make_spatial(*theta[:3])
        fits.append((padding,theta,np.std(residual(sol.x)),S))
        print("spectral",padding,"[alpha,kappa,blur,rho,scale]",np.round(theta,5),
              "scatter",round(np.std(residual(sol.x)),5),
              "r1,r2",np.round([S[7,8],S[7,9]],5))
# Flexible positive mixtures, separately for luminance and the two chromatic directions.
lengths=[0.,0.75,1.5,3.,6.,np.inf]
spatials=np.array([np.eye(15) if l==0 else
                    (np.ones((15,15)) if np.isinf(l) else np.exp(-d2/(2*l*l)))
                    for l in lengths])
P=np.ones((3,3))/3
color_bases=[P,np.eye(3)-P]
for padding in [False,True]:
    cols=[]
    for color in color_bases:
        for S in spatials:
            cols.append(np.einsum("icp,cd,pq,idq->i",wf,color,S*(M if padding else 1),wf,optimize=True))
    design=np.array(cols).T
    target=np.ones(32)-(mean_var if padding else 0)
    coeff,_=nnls(design,target)
    e=design@coeff+(mean_var if padding else 0)
    print("RBF mixture",padding,"coefficients (luma then chroma)",coeff.reshape(2,-1))
    print("energy RMS",np.sqrt(np.mean((e-1)**2)),"log scatter",np.std(np.log(e)))
    for c in range(2):
        S=np.einsum("k,kpq->pq",coeff.reshape(2,-1)[c],spatials)
        print("component",c,"variance,r1,r2",S[7,7],S[7,8]/S[7,7],S[7,9]/S[7,7])
    np.savez("/work/rbf_metric_"+str(padding)+".npz",coeff=coeff.reshape(2,-1),spatials=spatials,
             lengths=lengths,mu=mu,valid=valid)
np.savez("/work/spectral_metric_fits.npz",
         theta=np.array([f[1] for f in fits]),padding=np.array([f[0] for f in fits]),
         scatter=np.array([f[2] for f in fits]),S=np.array([f[3] for f in fits]),
         mu=mu,mean_var=mean_var,valid=valid)
