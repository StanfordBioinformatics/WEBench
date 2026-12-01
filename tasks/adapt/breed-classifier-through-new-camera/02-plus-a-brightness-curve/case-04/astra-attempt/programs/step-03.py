# WHY: Infer coarse normalization statistics from weight tensors alone.
# No images, network outputs, or activations are used.
import numpy as np
from scipy.optimize import least_squares
D = np.load("/work/source_arrays.npz")
w = D["conv1_w"].reshape(32,3,15)
b = D["conv1_b"]
S = w.sum(axis=2)
mu = np.linalg.lstsq(S, -b, rcond=None)[0]
coords = np.array([(r,c) for r in range(3) for c in range(5)])
dist = np.linalg.norm(coords[:,None,:]-coords[None,:,:], axis=2)

def unpack(t):
    L = np.array([[np.exp(t[0]),0,0],
                  [t[1],np.exp(t[2]),0],
                  [t[3],t[4],np.exp(t[5])]])
    C = L @ L.T
    ell = np.exp(t[6])
    nugget = 1/(1+np.exp(-t[7]))
    T = (1-nugget)*np.exp(-dist/ell)+nugget*np.eye(15)
    return C,T,ell,nugget

def objective(t):
    C,T,_,_ = unpack(t)
    q = np.einsum("icp,cd,pq,idq->i",w,C,T,w)
    return np.log(np.maximum(q,1e-12))

C0 = np.full((3,3),1.0)
np.fill_diagonal(C0,1.2)
L = np.linalg.cholesky(C0)
t0 = np.array([np.log(L[0,0]),L[1,0],np.log(L[1,1]),
               L[2,0],L[2,1],np.log(L[2,2]),np.log(3),-4])
res = least_squares(objective,t0,loss="soft_l1",f_scale=.15,
                    bounds=([-3,-5,-3,-5,-5,-3,-2,-10],
                            [2,5,2,5,5,2,5,2]),
                    max_nfev=2000)
C,T,ell,nugget = unpack(res.x)
print("Inferred standardized mean:",mu)
print("Inferred pixel mean:",.5+.25*mu)
print("Inferred standardized RGB covariance:\n",C)
print("Inferred pixel standard deviations:",np.sqrt(np.diag(C))*.25)
print("Inferred RGB correlations:\n",C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("Spatial length, nugget:",ell,nugget)
print("Normalization quadratic forms:",
      np.round(np.einsum("icp,cd,pq,idq->i",w,C,T,w),3))
print("Log residual RMS:",np.sqrt(np.mean(objective(res.x)**2)))
np.savez("/work/weight_statistics.npz",mean=mu,covariance=C,
         spatial_covariance=T,spatial_length=ell,nugget=nugget)
