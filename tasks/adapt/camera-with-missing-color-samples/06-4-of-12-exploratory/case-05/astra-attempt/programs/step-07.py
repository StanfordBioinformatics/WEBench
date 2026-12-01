# WHY: Derive a fixed Gaussian moment calibration from BN weights and covariance,
# then decompose redundant affine filter vectors. No example activations are used.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
D=np.load("/work/source_arrays.npz")
Q=np.load("/work/full_moments.npz")
N={k:v.copy() for k,v in np.load("/work/cell_lmmse.npz").items()}
v0=Q["v0"]; vp=Q["vp"]
g=D["bn1_g"]; b=D["bn1_b"]
s=np.abs(g)*np.sqrt(v0/(D["bn1_var"]+1e-5))
sp=np.abs(g)*np.sqrt(vp/(D["bn1_var"]+1e-5))
phi=lambda x: np.exp(-.5*x*x)/np.sqrt(2*np.pi)
prob=ndtr(b/s)
mean=s*phi(b/s)+b*prob
# Choose new ReLU affine parameters to preserve the Gaussian mean and
# mean derivative of each source feature after conditional variance reduction.
t=np.empty(96)
for i in range(96):
    target=mean[i]/(sp[i]*prob[i])
    t[i]=brentq(lambda z:z+phi(z)/ndtr(z)-target,-10,100)
alpha=prob/ndtr(t)
beta=alpha*sp*t
N["bn1_g"]=g*alpha
N["bn1_b"]=beta
np.savez("/work/local_moments.npz",**N)
print("BN1 gain multiplier quantiles:",np.percentile(alpha,[0,10,25,50,75,90,100]))
print("BN1 calibrated bias quantiles:",np.percentile(beta,[0,10,25,50,75,90,100]))
# Algebraic moment identities, not forward evaluations.
newmean=alpha*sp*phi(t)+beta*ndtr(t)
print("Mean constraint error:",np.max(np.abs(newmean-mean)))
print("Derivative constraint error:",np.max(np.abs(alpha*ndtr(t)-prob)))

# Whitened affine filter coordinates for a weight-only redundancy analysis.
S=Q["M"]@Q["C"]@Q["M"].T
vals,U=np.linalg.eigh(S)
Sroot=(U*np.sqrt(vals))@U.T
A=(N["bn1_g"]/np.sqrt(N["bn1_var"]+1e-5))[:,None]*N["conv1_w"][:,0].reshape(96,4)
aug=np.column_stack([A@Sroot,beta])
W2=D["conv2_w"].copy()
removed=[]; protected=set(); merges=[]
for step in range(8):
    best=None
    for i in range(96):
        if i in removed or i in protected: continue
        importance=np.sum(W2[:,i]**2)
        for j in range(96):
            if i==j or j in removed: continue
            factor=mean[i]/mean[j]  # preserves the analytic feature mean
            err=np.sum((aug[i]-factor*aug[j])**2)
            cost=importance*err
            if best is None or cost<best[0]:
                best=(cost,i,j,factor,err)
    cost,i,j,factor,err=best
    W2[:,j]+=factor*W2[:,i]
    W2[:,i]=0
    removed.append(i); protected.add(j)
    merges.append([i,j,factor,err,cost])
print("Merges (removed, retained, scale, affine error^2, weighted error^2):")
for m in merges: print(m)
# Source and merged linear Hermite components are tensor products, not activations.
K=D["conv1_w"].reshape(96,12)
B=(D["bn1_g"]/np.sqrt(D["bn1_var"]+1e-5))[:,None]*K
F=np.einsum("oihw,ij->ohwj",D["conv2_w"],prob[:,None]*B).reshape(64,180)
Fl=np.einsum("oihw,ij->ohwj",W2,(prob[:,None]*B)@Q["L"]).reshape(64,60)
E=np.load("/work/spatial_moments.npz")
Delta=F@E["Le"]-Fl
corrvar=np.einsum("oi,ij,oj->o",Delta,E["Se"],Delta)
print("Spatial/relay linear correction RMS in BN2 units:",
      np.percentile(np.sqrt(corrvar/(D["bn2_var"]+1e-5)),[0,10,25,50,75,90,100]))
np.savez("/work/relay_design.npz",W2=W2,removed=np.array(removed),merges=np.array(merges),
         Delta=Delta,prob=prob,alpha=alpha,beta=beta,mean=mean)
