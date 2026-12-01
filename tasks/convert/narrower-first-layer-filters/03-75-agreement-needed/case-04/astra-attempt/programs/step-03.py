# WHY: Compare structured kernel metrics using only folded-weight energies and adjacent-layer norms.
import numpy as np
from scipy.optimize import minimize

W = np.load("/work/source_weights.npz")
w = W["conv1_w"].reshape(32,3,15)
n2 = np.sum(W["conv2_w"]**2,axis=(0,2,3))
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fy*fy+fx*fx+(2*np.pi/64)**2
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dy=coords[:,None,0]-coords[None,:,0]
dx=coords[:,None,1]-coords[None,:,1]

def calc(alpha,rho,sigma=0):
    spec=r2**(-alpha/2)*np.exp(-sigma*sigma*(fx*fx+fy*fy))
    c=np.fft.ifft2(spec).real
    c/=c[0,0]
    S=c[dy%N,dx%N]
    R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    v=np.einsum("oci,cd,ij,odj->o",w,R,S,w)
    return v,c[0,1],c[0,2]

for exponent in (0,.5,1,1.5,2):
    def obj(p):
        v,*_=calc(*p)
        return np.var(np.log(v)-exponent*np.log(n2))
    result=minimize(obj,[3,.9],bounds=[(1.5,4.5),(.5,.995)],method="Nelder-Mead")
    a,r=result.x
    v,c1,c2=calc(a,r)
    print("norm exponent",exponent,"alpha/rho",np.round(result.x,4),
          "log SD",round(np.sqrt(result.fun),4),"spatial corr",round(c1,4),round(c2,4))
print("alpha / rho / smoothing comparisons")
for a,r,s in [(2.2,.9,0),(2.2,.95,.5),(2.2,.95,.7),(2.8,.93,0),(3.0,.93,0),(3.2,.94,0),(3.5,.957,0)]:
    v,c1,c2=calc(a,r,s)
    print((a,r,s),"energy",np.round(v,2),
          "SD",round(np.std(np.log(v)),3),
          "norm-adjusted SD",round(np.std(np.log(v/n2)),3),
          "corr",round(c1,4),round(c2,4))
