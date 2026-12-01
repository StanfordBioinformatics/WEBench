# WHY: Incorporate exact 64x64 padding/reflection geometry into weight-space covariance operators.
import numpy as np
from scipy.optimize import nnls
from scipy.ndimage import correlate1d
D=np.load("/work/source_arrays.npz")
P=np.load("/work/kernel_prior_analysis.npz")
T=np.load("/work/analytic_inverse.npz")
K=D["conv1_w"].reshape(32,45)
mu=T["mu"]; scales=P["scales"]
L=np.ones((3,3))/3; Q=np.eye(3)-L
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
locations=centres[:,None,:]+xy[None,:,:]
valid=np.all((locations>=0)&(locations<64),axis=-1).astype(float)
vbar=valid.mean(axis=0)
vp=valid.T@valid/len(centres)
vm=vp-np.outer(vbar,vbar)
clipped=np.clip(locations,0,63)
ids=clipped[:,:,0]*64+clipped[:,:,1]
dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1)
def matrix(T):
    return T.transpose(2,0,3,1).reshape(45,45)
mean_cov=matrix(vm[:,:,None,None]*np.outer(mu,mu))
G=[]
for color in [L,Q]:
    for length in scales:
        cov=matrix((vp*np.exp(-dist/length))[:,:,None,None]*color)
        G.append(np.einsum("oi,ij,oj->o",K,cov,K))
G=np.array(G).T
mean_term=np.einsum("oi,ij,oj->o",K,mean_cov,K)
coefs,res=nnls(G,np.maximum(1-mean_term,0))
coefs=coefs.reshape(2,-1)
print("Boundary-aware covariance coefficients:\n",coefs)
print("Padding-mean quadratic contributions:",mean_term)
print("Gram-equation RMS:",res/np.sqrt(32))
print("Estimated source pixel covariance:\n",coefs[0].sum()*L+coefs[1].sum()*Q)
# Covariance operators, not images: axes are (source_y, source_x, destination_y, destination_x).
dy=np.arange(64)[:,None]-np.arange(64)[None,:]
radius=np.sqrt(dy[:,None,:,None]**2+dy[None,:,None,:]**2)
bl=D["cam_blur"]
vp_samples=valid[:,:,None]*valid[:,None,:]
ops=[]
diag_maps=[]
curve_samples=None
for component in range(2):
    cov=np.zeros_like(radius)
    for c,length in zip(coefs[component],scales):
        if c:
            cov+=c*np.exp(-radius/length)
    xx=(vp*np.sum(coefs[component][None,None,:]*
                 np.exp(-dist[:,:,None]/scales),axis=-1))
    cov=correlate1d(cov,bl,axis=2,mode="mirror")
    cov=correlate1d(cov,bl,axis=3,mode="mirror")
    flat=cov.reshape(4096,4096)
    xb=(flat[ids[:,:,None],ids[:,None,:]]*vp_samples).mean(axis=0)
    cov=correlate1d(cov,bl,axis=0,mode="mirror")
    cov=correlate1d(cov,bl,axis=1,mode="mirror")
    flat=cov.reshape(4096,4096)
    bb_samples=flat[ids[:,:,None],ids[:,None,:]]
    bc=(bb_samples*vp_samples).mean(axis=0)
    diag_maps.append(np.diag(flat).copy())
    ops.append(np.array([xx,xb,bc]))
    if component==0:
        curve_samples=(bb_samples**2*vp_samples).mean(axis=0)
    del flat,cov
ops=np.array(ops); diag_maps=np.array(diag_maps)
print("Blurred covariance diagonal ranges:",[(a.min(),a.mean(),a.max()) for a in diag_maps])
np.savez("/work/boundary_operators.npz",ops=ops,diag_maps=diag_maps,
         curve_samples=curve_samples,mean_cov=mean_cov,coefs=coefs,
         mu=mu,valid=vbar,vm=vm,G=G,mean_term=mean_term,
         uncertainty=res/np.sqrt(32))
