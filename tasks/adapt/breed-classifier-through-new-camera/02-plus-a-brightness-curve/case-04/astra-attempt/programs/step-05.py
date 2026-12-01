# WHY: Construct the final network by analytic camera compensation and
# weight-only normalization. No network is executed or fitted to examples.
import numpy as np
from scipy.optimize import least_squares
from scipy.special import hyp2f1

D = np.load("/work/source_arrays.npz")
names = [k for k in D.files if not k.startswith("cam_")]
w = D["conv1_w"].reshape(32,3,15)
b = D["conv1_b"]

# Exact conv1 padding geometry, independent of any image.
coords = np.array([(r,c) for r in range(3) for c in range(5)])
positions = np.array([(r,c) for r in range(32) for c in range(32)])
indices = 2*positions[:,None,:] + coords[None,:,:] - np.array([1,2])
mask = np.all((indices>=0)&(indices<64),axis=2).astype(np.float64)
V1 = mask.mean(axis=0)
V2 = mask.T @ mask / len(mask)
Vmean = V2-np.outer(V1,V1)
S = np.einsum("icp,p->ic",w,V1)
mu = np.linalg.lstsq(S,-b,rcond=None)[0]
dist = np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=2)

def boundary_quadratic(kernels, mean):
    a = np.einsum("icp,c->ip",kernels,mean)
    return np.einsum("ip,pq,iq->i",a,Vmean,a)

q_boundary = boundary_quadratic(w,mu)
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
    q = np.einsum("icp,cd,pq,idq->i",w,C,T*V2,w)+q_boundary
    return np.log(np.maximum(q,1e-12))

Q = np.load("/work/weight_statistics.npz")
L = np.linalg.cholesky(Q["covariance"])
t0 = np.array([np.log(L[0,0]),L[1,0],np.log(L[1,1]),
               L[2,0],L[2,1],np.log(L[2,2]),
               np.log(float(Q["spatial_length"])),-9.9])
fit = least_squares(objective,t0,loss="soft_l1",f_scale=.15,
                    bounds=([-3,-5,-3,-5,-5,-3,-2,-10],
                            [2,5,2,5,5,2,5,2]),max_nfev=2000)
C,T,ell,nugget = unpack(fit.x)

# Analytic moments of each bounded scalar camera channel.
M = D["cam_mix"]*D["cam_gain"][0]
gam = D["cam_gamma"]
s = M.sum(axis=1)
lo = (1-s)/2
mean_u = .5+M@mu/4
Cu = M@C@M.T/16
sd_u = np.sqrt(np.diag(Cu))
mt = (mean_u-lo)/s
vt = sd_u**2/s**2
concentration = mt*(1-mt)/vt-1
alpha, beta = mt*concentration,(1-mt)*concentration
assert np.all(alpha>0) and np.all(beta>0)
def moment(power):
    return lo**power*hyp2f1(-power,alpha,alpha+beta,-s/lo)
mean_y = .5*2**gam*moment(gam)
var_y = .25*2**(2*gam)*moment(2*gam)-mean_y**2
sd_y = np.sqrt(var_y)
cross_uy = .5*2**gam*moment(gam+1)-mean_u*mean_y
rho = np.clip(cross_uy/(sd_u*sd_y),0,1)
slope = sd_u/sd_y
A = np.linalg.solve(M,np.diag(slope))
mu_y = 4*(mean_y-.5)
base = np.einsum("icp,cd->idp",w,A)

# A PSD second-order covariance model: the exact scalar linear component
# plus a quadratic correlated remainder, with exact marginal variances.
R = Cu/np.outer(sd_u,sd_u)
linear_sd = 4*sd_y*rho
curved_sd = 4*sd_y*np.sqrt(np.maximum(1-rho**2,0))
Cy1 = np.outer(linear_sd,linear_sd)*R
Cy2 = np.outer(curved_sd,curved_sd)*(R**2)
q_source = np.einsum("icp,cd,pq,idq->i",w,C,T*V2,w)+q_boundary
q_camera = (
    np.einsum("icp,cd,pq,idq->i",base,Cy1,T*V2,base)
    + np.einsum("icp,cd,pq,idq->i",base,Cy2,(T**2)*V2,base)
    + boundary_quadratic(base,mu_y)
)
gain = np.sqrt(q_source/q_camera)
adapted = gain[:,None,None]*base
S_adapted = np.einsum("icp,p->ic",adapted,V1)
new_b = b+S@mu-S_adapted@mu_y

answer = {k: np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["conv1_w"] = adapted.reshape(D["conv1_w"].shape)
answer["conv1_b"] = new_b
assert len(answer)==17
assert all(a.dtype==np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a))<=1e6 for a in answer.values())
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_statistics.npz",
         mean=mu,covariance=C,spatial_covariance=T,
         A=A,channel_inverse_slopes=slope,filter_gains=gain,
         mean_y=mean_y,camera_linear_correlation=rho,
         alpha=alpha,beta=beta)

print("Saved /work/answer.npz; design fixed before behavioral tests.")
print("Padding-aware inferred pixel mean:",.5+.25*mu)
print("Inferred pixel SD:",.25*np.sqrt(np.diag(C)))
print("Weight normalization log residual RMS:",
      np.sqrt(np.mean(objective(fit.x)**2)))
print("Inverse response slopes:",slope)
print("Camera scalar linear correlations:",rho)
print("Per-filter normalization gains:",np.round(gain,5))
print("Largest absolute submitted entry:",
      max(np.max(np.abs(a)) for a in answer.values()))
print("Changed arrays:",
      [k for k in names if not np.array_equal(answer[k],D[k])])
