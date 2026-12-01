# WHY: Compute a weight-only spatial importance measure from squared connection
# weights, and fit a full colour covariance to kernel norms. This is not a
# forward network calculation and uses no images, outputs, or activations.
import numpy as np
from scipy.optimize import minimize

z=np.load("/work/source_weights.npz")
# A reverse sum of squared path weights. Pooling distributes path mass uniformly;
# this is an algebraic sensitivity surrogate, not a network evaluation.
def reverse_paths(mass, kernel, input_hw, stride=1, dilation=1, padding=(0,0), groups=1):
    outc, ci, kh, kw=kernel.shape
    ih,iw=input_hw; oh,ow=mass.shape[1:]
    inc=ci*groups; co=outc//groups
    ans=np.zeros((inc,ih,iw),float)
    for u in range(kh):
        yy=np.arange(oh)*stride+u*dilation-padding[0]
        oy=np.flatnonzero((yy>=0)&(yy<ih)); iy=yy[oy]
        for v in range(kw):
            xx=np.arange(ow)*stride+v*dilation-padding[1]
            ox=np.flatnonzero((xx>=0)&(xx<iw)); ix=xx[ox]
            for g in range(groups):
                block=mass[g*co:(g+1)*co][:,oy[:,None],ox[None,:]]
                contribution=np.einsum("oc,oyx->cyx",
                    kernel[g*co:(g+1)*co,:,u,v]**2,block)
                ans[g*ci:(g+1)*ci,iy[:,None],ix[None,:]] += contribution
    return ans
importance=(z["fc2_w"]**2).sum(0)@(z["fc1_w"]**2)
m=np.broadcast_to(importance[:,None,None],(128,8,8)).copy()
m=reverse_paths(m,z["conv6_w"],(8,8),padding=(3,0))
m=reverse_paths(m,z["conv5_w"],(8,8),padding=(0,3))
k=z["conv4_w"].copy()
for c in range(96): k[c,c%24,1,1]+=1
m=reverse_paths(m,k,(8,8),padding=(1,1),groups=4)
m=np.repeat(np.repeat(m,2,1),2,2)/4
m=reverse_paths(m,z["conv3_w"],(16,16),dilation=2,padding=(2,2))
m=reverse_paths(m,z["conv2_w"],(32,32),stride=2,padding=(2,1))
mass=m.sum(0); mass/=mass.sum()
print("Relative path importance, edge rows:",np.round(32*mass.sum(1)[[0,1,2,15,29,30,31]],3))
print("Relative path importance, edge cols:",np.round(32*mass.sum(0)[[0,1,2,15,29,30,31]],3))
geo=np.load("/work/spatial_geometry.npz")
coords=geo["coords"]; pad=geo["pad"]; Q=geo["Q"]
mask=np.zeros((32,32,15))
for i in range(32):
    for j in range(32):
        pxy=coords+np.array([2*i,2*j])
        mask[i,j]=np.all((pxy>=0)&(pxy<64),axis=1)
pathpad=np.einsum("ij,ija,ijb->ab",mass,mask,mask)
np.save("/work/path_padding.npy",pathpad)
print("Path-weighted padding relative to uniform:",np.round(
    ((1-pathpad)[pad<1]/(1-pad)[pad<1])[[0,-1]],3))
# Full colour covariance, parametrized as a Cholesky product in luma/RG/YB basis.
v=np.einsum("ac,ocij->oaij",Q,z["conv1_w"]).reshape(32,3,15)
N=256; freq=np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij"); r2=fx*fx+fy*fy
dy=coords[:,0,None]-coords[None,:,0]; dx=coords[:,1,None]-coords[None,:,1]
def matrices(p):
    a,s,lf,lr,lb,t1,t2,t3=p
    ps=(r2+np.exp(2*lf))**(-a/2)*np.exp(-4*np.pi**2*s*s*r2)
    cv=np.fft.ifft2(ps).real; cv/=cv[0,0]
    R=cv[dy%N,dx%N]
    L=np.array([[1,0,0],[t1,np.exp(lr/2),0],[t2,t3,np.exp(lb/2)]])
    return R,L@L.T
def objective(p,detail=False):
    R,Cc=matrices(p)
    e=np.einsum("oci,ij,cd,odj->o",v,R*pad,Cc,v)
    logs=np.log(e)
    loss=np.var(logs)
    return (loss,e) if detail else loss
p0=np.load("/work/prior_fits.npz")["pad1_same"]
start=[*p0,0,0,0]
bounds=[(1.,3.8),(0,.9),(np.log(1/256),np.log(1/12)),
        (np.log(.002),np.log(.5)),(np.log(.002),np.log(.5)),
        (-.3,.3),(-.3,.3),(-.3,.3)]
res=minimize(objective,start,method="L-BFGS-B",bounds=bounds)
R,Cc=matrices(res.x)
print("Full-colour weight-isotropy fit:",res.success,"loss",res.fun)
print("alpha, blur, f0:",res.x[0],res.x[1],np.exp(res.x[2]))
print("Colour covariance:\n",np.round(Cc,5))
print("Weighted kernel norms squared:",np.round(objective(res.x,True)[1],3))
np.savez("/work/refined_prior.npz",parameters=res.x,R=R,Cc=Cc,Q=Q,
         coords=coords,pathpad=pathpad,uniformpad=pad)
