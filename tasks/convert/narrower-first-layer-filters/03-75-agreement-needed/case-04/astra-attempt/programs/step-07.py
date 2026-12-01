# WHY: Analyze exact padding masks in kernel covariance metrics, without evaluating any input or network.
import numpy as np
from scipy.optimize import minimize
W=np.load("/work/source_weights.npz")
w=W["conv1_w"].reshape(32,3,15)
designs=np.load("/work/kernel_designs.npz")
n2=np.sum(W["conv2_w"]**2,axis=(0,2,3))
N=128
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=fx*fx+fy*fy+(2*np.pi/64)**2
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inside=np.flatnonzero(abs(pos[:,1])<=1)
d=pos[:,None,:]-pos[None,:,:]
centres=2*np.arange(32)
my=(centres[:,None]+pos[None,:,0]>=0)&(centres[:,None]+pos[None,:,0]<64)
mx=(centres[:,None]+pos[None,:,1]>=0)&(centres[:,None]+pos[None,:,1]<64)
mask=(my.astype(float).T@my/32)*(mx.astype(float).T@mx/32)

def covariances(alpha):
    c=np.fft.ifft2(r2**(-alpha/2)).real
    c/=c[0,0]
    S=c[d[:,:,0]%N,d[:,:,1]%N]
    return S,S*mask

def evaluate(p,padded):
    alpha,rho,exponent=p
    S,Sp=covariances(alpha)
    if padded: S=Sp
    R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    v=np.einsum("oci,cd,ij,odj->o",w,R,S,w)
    return np.var(np.log(v)-exponent*np.log(n2))

for padded in (False,True):
    res=minimize(lambda p:evaluate(p,padded),[3.25,.95,.6],
                 bounds=[(1.5,4.5),(.65,.995),(0,1.5)],
                 method="Nelder-Mead",options={"maxiter":1500})
    print("padded",padded,"metric parameters",res.x,
          "residual SD",np.sqrt(res.fun))
S,Sp=covariances(3.25)
R=.047*np.eye(3)+.953*np.ones((3,3))
vs=np.einsum("oci,cd,ij,odj->o",w,R,S,w)
vp=np.einsum("oci,cd,ij,odj->o",w,R,Sp,w)
print("padding/interior energy ratios:",np.round(vp/vs,3))
for name in ("raw_0","matched_0","raw_0.5","matched_0.5","matched_1"):
    k=designs[name].reshape(32,3,9)
    e=-w.copy()
    e[:,:,inside]+=k
    errors=np.einsum("oci,cd,ij,odj->o",e,R,S,e)
    errors_pad=np.einsum("oci,cd,ij,odj->o",e,R,Sp,e)
    print(name,"interior / padded kernel errors:",
          float(n2@errors),float(n2@errors_pad))
np.savez("/work/padding_metric.npz",mask=mask)
