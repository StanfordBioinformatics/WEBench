# WHY: Construct four rank-24 candidates from algebraic weight objectives,
# using only weights and calibration mean/covariance; no network evaluations.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path

Z = np.load("/work/source_arrays.npz")
T = np.load("/work/moments.npz")
A,M,L,b = [Z[k] for k in ("W","M","L","b")]
m,S,C = [T[k] for k in ("mean","cov","second")]
r = 24

def root(A, inverse=False):
    s,Q = np.linalg.eigh((A+A.T)/2)
    s = np.maximum(s, max(s.max()*1e-12, 1e-14))
    return (Q*(1/np.sqrt(s) if inverse else np.sqrt(s)))@Q.T

def compress(H, preserve_mean=False):
    Hh, Hi = root(H), root(H,True)
    Ch, Ci = root(C), root(C,True)
    B = Hh@A@Ch
    if preserve_mean:
        u = Hh@A@m
        u /= np.linalg.norm(u)
        B0 = B - np.outer(u,u@B)
        q,s,v = np.linalg.svd(B0,full_matrices=False)
        # Mean preservation follows from B0 @ C^(-1/2) @ m == 0.
        UU = np.column_stack((u,q[:,:r-1]*np.sqrt(s[:r-1])))
        VV = np.vstack((u@B,np.sqrt(s[:r-1])[:,None]*v[:r-1]))
    else:
        q,s,v = np.linalg.svd(B,full_matrices=False)
        UU = q[:,:r]*np.sqrt(s[:r])
        VV = np.sqrt(s[:r])[:,None]*v[:r]
    U,V = Hi@UU,VV@Ci
    return U,V

G = M.T@M + (L.T@L)/8
dg = np.diag(G)
# Linear-plus-diagonal metric from the ReLU linear/absolute-value split.
Hhead = (G+np.diag(dg))/4

# Closed-form coefficient matrices from projected summary moments.
mu = A@m+b
Sg = A@S@A.T
sd = np.sqrt(np.maximum(np.diag(Sg),1e-14))
z = mu/sd
p = ndtr(z)
Pind = np.outer(p,p)+np.diag(p*(1-p))
corr = np.clip(Sg/np.outer(sd,sd),-.999999999, .999999999)
np.fill_diagonal(corr,0)
# Plackett's one-dimensional integral for the bivariate Gaussian orthant
# coefficient; deterministic quadrature is over correlations, not inputs.
nodes,weights = leggauss(96)
covgate = np.zeros((128,128))
for node,weight in zip(nodes,weights):
    t = corr*(node+1)/2
    den = 1-t*t
    expo = -(z[:,None]**2 - 2*t*np.outer(z,z) + z[None,:]**2)/(2*den)
    covgate += weight*np.exp(expo)/(2*np.pi*np.sqrt(den))
covgate *= corr/2
Pjoint = np.outer(p,p)+covgate
np.fill_diagonal(Pjoint,p)
Pjoint = (Pjoint+Pjoint.T)/2
print("joint coefficient minimum eigenvalue:",np.linalg.eigvalsh(Pjoint)[0])

Hind = G*Pind + .01*np.diag(dg)
Hjoint = G*Pjoint + .01*np.diag(dg)
designs = [
    ("covariance",np.eye(128),False),
    ("head_metric",Hhead,False),
    ("moment_independent",Hind,True),
    ("moment_joint",Hjoint,True),
]
Path("/work/designs").mkdir(exist_ok=True)
for name,H,constrain in designs:
    U,V = compress(H,constrain)
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    E=U@V-A
    print(name, "weighted weight error",np.trace(H@E@C@E.T),
          "unweighted moment error",np.trace(E@C@E.T),
          "mean preservation error",np.linalg.norm(E@m),
          "max factor",max(np.abs(U).max(),np.abs(V).max()))
np.savez("/work/design_metrics.npz",G=G,Hhead=Hhead,Hind=Hind,Hjoint=Hjoint,Pjoint=Pjoint)
# Default submission is the most structurally detailed, predeclared design.
import shutil
shutil.copyfile("/work/moment_joint.npz","/work/answer.npz")
Path("/work/designs/README.txt").write_text(
    "Four fixed weight-only constructions. All use shrinkage second moments. "
    "Head Gram is M.T M + L.T L/8. Moment designs preserve W mean. "
    "Moment_joint is the default; its coefficient matrix is algebraically "
    "computed from Gaussian orthant coefficients of projected summary moments. "
    "No per-image activations or network outputs enter construction."
)
