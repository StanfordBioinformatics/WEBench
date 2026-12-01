# WHY: Inspect spatially smoothed filter geometry and head directions, using weights only.
import numpy as np
from scipy.linalg import block_diag
z=np.load("/work/source_weights.npz")
s=np.load("/work/weight_stats.npz")
def metric(kh,kw,ell,rgb=False):
    yy,xx=np.mgrid[:kh,:kw]
    p=np.stack([yy.ravel(),xx.ravel()],1)
    d=((p[:,None]-p[None,:])**2).sum(2)**.5
    sp=np.exp(-d/ell)
    return np.kron(np.full((3,3),.85)+np.eye(3)*.15,sp) if rgb else sp
a=z["conv1_w"].reshape(32,-1)
M=metric(3,5,2,True)
g=a@M@a.T
n=np.sqrt(np.diag(g))
cos=g/(n[:,None]*n[None,:])
np.fill_diagonal(cos,-np.inf)
print("conv1 smooth-metric neighbors")
for i in range(32):
    j=np.argsort(cos[i])[-3:][::-1]
    print(i,"scale",round(float(n[i]),3),"neighbors",j.tolist(),np.round(cos[i,j],3))
w6=z["conv6_w"]
m5=s["m5"]
# A scale proxy: weighted row norms, with an analytic spatial metric.
K=metric(7,1,2)
v=np.einsum("oik,kl,oil,i->o",w6[:,:,:,0],K,w6[:,:,:,0],(m5*np.sqrt(2*np.pi))**2)
m6=np.sqrt(v)/np.sqrt(2*np.pi)
print("conv6 scale proxy",np.round(np.quantile(m6,[0,.25,.5,.75,1]),3))
print("head row sum quantiles",np.round(np.quantile(z["fc1_w"].sum(1),[0,.1,.25,.5,.75,.9,1]),3))
print("head directions along scale proxy",np.round(np.quantile(z["fc1_w"]@m6+z["fc1_b"],[0,.1,.25,.5,.75,.9,1]),3))
np.save("/work/m6_proxy.npy",m6)
