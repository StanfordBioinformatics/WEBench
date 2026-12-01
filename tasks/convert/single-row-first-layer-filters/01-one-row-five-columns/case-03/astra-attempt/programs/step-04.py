# WHY: Infer a kernel smoothness metric from folded-filter norm balance only; this optimization uses no inputs, outputs, or activations.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].reshape(32,3,15)
nextnorm=np.linalg.norm(D["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
N=128
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
base=fx*fx+fy*fy+(2*np.pi/64)**2
def metric(alpha):
    ac=np.fft.ifft2(base**(-alpha/2)).real
    ac/=ac[0,0]
    return ac[delta[:,:,0]%N,delta[:,:,1]%N]
def calc(p, beta=None):
    alpha,rho=p[:2]
    if beta is None: beta=p[2]
    C=metric(alpha)
    col=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    q=np.einsum("oci,cd,ij,odj->o",w,col,C,w)
    logratio=.5*np.log(q)-beta*np.log(nextnorm)
    e=logratio-logratio.mean()
    return np.mean(e*e),q,e
results=[]
for beta in (0.,1.,None):
    start=[3.,.9]+([] if beta is not None else [.5])
    bounds=[(2.,4.),(.5,.995)]+([] if beta is not None else [(0.,1.5)])
    opt=minimize(lambda p:calc(p,beta)[0],start,bounds=bounds,method="Nelder-Mead",
                 options={"xatol":1e-8,"fatol":1e-12,"maxiter":600})
    loss,q,e=calc(opt.x,beta)
    print("Fixed beta",beta,"parameters",opt.x,"log-norm spread",np.sqrt(loss))
    print("Residual log norms:",np.round(e,3))
    results.append(opt.x)
np.savez("/work/norm_metric_inference.npz",
         uniform=results[0],balanced=results[1],free=results[2])
