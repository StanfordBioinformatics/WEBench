# WHY: Compare analytic filter-energy metrics and inspect channel/spatial structure.
# This uses weights only; it does not evaluate any network on an input.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/original_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]; v=z["conv2_w"]
pos=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
tar=np.array([(0,x) for x in [-1,0,1]],float)
A=w.reshape(32,45)
luma=w.sum(axis=1)/np.sqrt(3)
chroma=w-luma[:,None]/np.sqrt(3)
print("luminance fraction of Euclidean coefficient energy",
      np.round(np.sum(luma*luma,axis=(1,2))/np.sum(w*w,axis=(1,2,3)),3))
dx=np.sum(w.sum(axis=1)*pos[:,1].reshape(3,5),axis=(1,2))
dy=np.sum(w.sum(axis=1)*pos[:,0].reshape(3,5),axis=(1,2))
print("horizontal moments",np.round(dx,3))
print("vertical moments",np.round(dy,3))
for rho in [.85,.93,.97]:
    for lmin in [.5,1.,1.5]:
        lengths=lmin*2.**np.arange(6)
        def c(a,bb):
            d=cdist(a,bb,"sqeuclidean")
            return .10+.90*np.exp(-d[:,:,None]/(2*lengths**2)).mean(axis=2)
        C=c(pos,pos); D=c(tar,tar); T=c(pos,tar)
        P=np.linalg.solve(D,T.T).T
        rgb=rho*np.ones((3,3))+(1-rho)*np.eye(3)
        K=(w.reshape(32,3,15)@P).reshape(32,9)
        old=np.einsum("oi,ij,oj->o",A,np.kron(rgb,C),A)
        new=np.einsum("oi,ij,oj->o",K,np.kron(rgb,D),K)
        print("\nrho",rho,"lmin",lmin,"C1",round(C[7,8],3))
        print("source norms",np.round(np.sqrt(old),2))
        print("retained ratios",np.round(np.sqrt(new/old),2))
print("\nSelected RGB filter coefficients")
for i in [1,6,9,21,22,24,31]:
    print("filter",i,"\n",np.round(w[i],3))
print("conv2 output-row norms",np.round(np.linalg.norm(v.reshape(64,-1),axis=1),3))
