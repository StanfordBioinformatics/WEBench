# WHY: Select a smooth kernel-coefficient metric using only norms of supplied weight tensors.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
G=np.load("/work/kernel_geometry.npz")
w=D["conv1_w"].reshape(32,3,15)
coords=G["coords"]; imp=G["importance"]
N=128
f=2*np.pi*np.fft.fftfreq(N)
lam=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
delta=coords[:,None,:]-coords[None,:,:]
# A fixed orthonormal luminance/chroma basis, used only for coefficient geometry.
U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float).T
U/=np.linalg.norm(U,axis=0)
def unpack(t):
    p, logcut, blur = t[:3]
    cutoff=np.exp(logcut)
    ac=np.fft.ifft2((cutoff**2+lam)**(-p)*np.exp(-blur*lam)).real
    ac/=ac[0,0]
    C=ac[delta[:,:,0]%N,delta[:,:,1]%N]
    # Six free parameters specify a positive-definite color metric.
    L=np.array([[np.exp(t[3]),0,0],[t[6],np.exp(t[4]),0],[t[7],t[8],np.exp(t[5])]])
    Q=U@L@L.T@U.T
    return C,Q
init=np.array([1.55,np.log(.12),.25,np.log(np.sqrt(2.9)),np.log(np.sqrt(.05)),np.log(np.sqrt(.05)),0,0,0])
def residual(t, exponent):
    C,Q=unpack(t)
    e=np.einsum("ocp,cd,pq,odq->o",w,Q,C,w)
    fit=.5*np.log(e)-exponent*np.log(imp)
    # Weak, stated regularization avoids selecting an extreme metric from only 32 filters.
    prior=np.array([(t[0]-1.55)/.5,(t[1]-np.log(.12))/1.0,
                    (t[2]-.25)/.5,(t[4]-init[4])/1.0,(t[5]-init[5])/1.0,
                    t[6]/.4,t[7]/.4,t[8]/.3])*.08
    return np.r_[fit,prior]
bounds=([.8,np.log(.025),0,-2,-4,-4,-1,-1,-1],
        [2.4,np.log(.5),1.25,2,1,1,1,1,1])
saved={}
for exponent in (.5,.75,1.0):
    opt=least_squares(residual,init,args=(exponent,),bounds=bounds,max_nfev=400,
                      ftol=1e-11,xtol=1e-11,gtol=1e-11)
    C,Q=unpack(opt.x)
    norms=np.sqrt(np.einsum("ocp,cd,pq,odq->o",w,Q,C,w))
    print("\ndownstream balancing exponent",exponent)
    print("spectral exponent/cutoff/blur:",opt.x[0],np.exp(opt.x[1]),opt.x[2])
    print("color metric:\n",Q)
    print("color correlations:\n",Q/np.sqrt(np.outer(np.diag(Q),np.diag(Q))))
    print("adjacent spatial correlation:",C[7,8])
    print("log-norm residual RMS:",np.sqrt(np.mean((np.log(norms)-exponent*np.log(imp))**2)))
    saved[f"C_{exponent}"]=C
    saved[f"Q_{exponent}"]=Q
    saved[f"params_{exponent}"]=opt.x
np.savez("/work/balanced_metrics.npz",**saved)
