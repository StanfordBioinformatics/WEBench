# WHY: Optimize a low-dimensional metric on weight tensors alone, to distinguish spectral slope, blur, and constant-colour components.
import numpy as np
from scipy.optimize import minimize

W=np.load("/work/source_weights.npz")
w=W["conv1_w"].reshape(32,3,15)
w2=W["conv2_w"]
raw_n2=np.sum(w2*w2,axis=(0,2,3))
row_scaled=w2/np.sqrt(np.sum(w2*w2,axis=(1,2,3)))[:,None,None,None]
balanced_n2=np.sum(row_scaled*row_scaled,axis=(0,2,3))
N=128
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
rr=fx*fx+fy*fy
r2=rr+(2*np.pi/64)**2
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d=coords[:,None,:]-coords[None,:,:]

def evaluate(p,n2,mode):
    # Parameters: slope, RGB correlation, adjacent-layer exponent, optional blur or DC.
    alpha,rho,exponent=p[:3]
    blur=p[3] if mode in ("blur","both") else 0.
    dc=p[-1] if mode in ("dc","both") else 0.
    spec=r2**(-alpha/2)*np.exp(-blur*blur*rr)
    c=np.fft.ifft2(spec).real
    c/=c[0,0]
    c=(c+dc)/(1+dc)
    S=c[d[:,:,0]%N,d[:,:,1]%N]
    R=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    v=np.einsum("oci,cd,ij,odj->o",w,R,S,w)
    residual=np.log(v)-exponent*np.log(n2)
    return np.var(residual),S,v

records=[]
for label,n2 in [("raw",raw_n2),("row-normalized",balanced_n2)]:
    for mode in ("power","blur","dc","both"):
        bounds=[(1.2,4.5),(.65,.995),(0,1.5)]
        initial=[3.2,.95,.5]
        if mode in ("blur","both"):
            bounds.append((0,1.2)); initial.append(.3)
        if mode in ("dc","both"):
            bounds.append((0,8)); initial.append(.2)
        res=minimize(lambda p:evaluate(p,n2,mode)[0],initial,
                     bounds=bounds,method="Nelder-Mead",
                     options={"maxiter":2500,"xatol":1e-7,"fatol":1e-10})
        val,S,v=evaluate(res.x,n2,mode)
        print(label,mode,"parameters",np.round(res.x,5),
              "log-energy residual SD",round(np.sqrt(val),5),
              "corr1,2",np.round(S[7,[8,9]],5),
              "converged",res.success)
        records.append((label,mode,res.x,val))
np.savez("/work/metric_balance.npz",
         raw_n2=raw_n2,balanced_n2=balanced_n2,
         **{label.replace("-","_")+"_"+mode:p for label,mode,p,val in records})
