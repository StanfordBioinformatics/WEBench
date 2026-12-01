# WHY: Summarize the dominant sensor-posterior mode and construct its direct inverse calibration from sensor parameters.
import numpy as np
F=np.load("/work/source_arrays.npz")
D=np.load("/work/statistics.npz")
H=np.load("/work/posterior_draws.npz")
t,l,beta,w=H["theta"],H["logs"],H["beta"],H["weight"]
mask=t[:,3]>0
print("dominant-mode posterior mass",w@mask)
w=w*mask; w/=w.sum()
theta=w@t
gain=w@np.exp(l)
betahat=w@beta
A=np.zeros((12,12))
planes=D["planes"]
def quantile(x,p):
    ind=np.argsort(x)
    return np.interp(p,np.cumsum(w[ind]),x[ind])
np.set_printoptions(precision=5,suppress=True)
for k,ij in enumerate(planes):
    c,s=np.cos(theta[k]),np.sin(theta[k])
    A[np.ix_(ij,ij)]=gain[k]*np.array([[c,-s],[s,c]])
    print("pair",k,"angle mean",theta[k],"gain mean",gain[k],
          "angle 10/50/90%",quantile(t[:,k],[.1,.5,.9]),
          "gain 10/50/90%",quantile(np.exp(l[:,k]),[.1,.5,.9]))
print("offset mean",betahat)
print("offset posterior sd",np.sqrt(w@((beta-betahat)**2)))
names=["mu","P","W1","b1","W2","b2","W3","b3"]
net={k:np.array(F[k],dtype=np.float64) for k in names}
net["mu"]=A@F["mu"]+betahat
net["P"]=F["P"]@np.linalg.inv(A)
np.savez("/work/dominant_mode_inverse.npz",**net)
np.savez("/work/dominant_mode_parameters.npz",A=A,beta=betahat,theta=theta,gain=gain)
print("calibrated mean",net["mu"])
print("calibrated P singular values",np.linalg.svd(net["P"],compute_uv=False))
