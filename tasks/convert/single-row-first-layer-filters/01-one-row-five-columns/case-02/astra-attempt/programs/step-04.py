# WHY: Infer a structured kernel metric from folded-weight norm balance; no examples, activations, or outputs are used.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].reshape(32,45)
dc=D["conv1_w"].sum(axis=(2,3))
b=D["conv1_b"]
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.sqrt(((coords[:,None]-coords[None,:])**2).sum(-1))
def metric(z):
    L,rho,p=z
    C=np.full((3,3),rho); np.fill_diagonal(C,1.)
    return np.kron(C,np.exp(-(dist/L)**p))
def knorm(Q):
    return np.sqrt(np.einsum("oi,ij,oj->o",w,Q,w))
def residual(z):
    n=knorm(metric(z))
    l=np.log(n)
    return l-l.mean()
fit=least_squares(residual,[12,.96,1.],bounds=([2,.75,.5],[80,.9995,1.9]),
                  loss="soft_l1",f_scale=.15,max_nfev=500)
Q=metric(fit.x)
norms=knorm(Q)
print("Norm-balance metric: length, RGB correlation, radial exponent:",fit.x)
print("Source metric norms:",np.round(norms,4))
print("Geometric mean norm:",np.exp(np.mean(np.log(norms))))
print("Log norm dispersion:",np.std(np.log(norms)))
for L,rho,p in [(4,.9,1),(10,.95,1),(16,.95,1),(10,.97,1),(16,.97,1)]:
    n=knorm(metric((L,rho,p)))
    print("fixed metric", (L,rho,p), "geomean, dispersion",np.exp(np.mean(np.log(n))), np.std(np.log(n)))
# b = beta_common - DC dot mean; this is regression between supplied weight tensors only.
A=np.column_stack([np.ones(32),-dc])
meanfit=least_squares(lambda z:A@z-b,[-.15,-.05,-.15,-.3],loss="soft_l1",f_scale=.06)
print("Folded-bias estimate: common beta, RGB means",meanfit.x)
print("Residual beta values:",np.round(b+dc@meanfit.x[1:],4))
mid=np.array([c*15+5+x for c in range(3) for x in range(5)])
Q0=Q[np.ix_(mid,mid)]
P=np.linalg.solve(Q0,Q[mid,:]).T
np.savez("/work/inferred_metric.npz",Q=Q,Q0=Q0,P=P,parameters=fit.x,
         source_norm=norms,mean=meanfit.x[1:],beta=meanfit.x[0])
