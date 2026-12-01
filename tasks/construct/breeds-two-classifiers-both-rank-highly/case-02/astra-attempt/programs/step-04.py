# WHY: Assess algebraic compression of residual and classifier weight matrices, without evaluating activations.
import numpy as np
from scipy.linalg import svdvals
z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=150)
m=z["t2_b4_w"].sum((2,3))+np.eye(96)
u=np.load("/work/affine_vectors.npz")["t2_3"]
f=z["t2_fc_w"]; f=f-f.mean(0)
h=f[:,:96]+2.5*f[:,96:]
for name,a in [("residual DC",m),("scaled residual DC",m*u),
               ("head-weighted residual DC",m*u*np.linalg.norm(h,axis=0)[:,None])]:
    n=np.linalg.norm(a,axis=1)
    c=(a/(n[:,None]+1e-12))@(a/(n[:,None]+1e-12)).T
    np.fill_diagonal(c,-1)
    s=svdvals(a)
    print(name, "nearest cosines",np.quantile(c.max(1),[0,.25,.5,.75,1]),
          "rank energies",[(r,round(float(np.sum(s[:r]**2)/np.sum(s*s)),4)) for r in [8,16,24,32,48]])
print("DC residual diagonal",np.quantile(np.diag(m),[0,.25,.5,.75,1]))
print("head DC path singular values",svdvals(h@m))
# A purely geometric 5-to-3 kernel projection, with an exact DC constraint.
L=np.diag([1.,2.,2.,2.,1.])-np.diag(np.ones(4),1)-np.diag(np.ones(4),-1)
E=np.eye(5)[:,1:4]
for strength in [.5,1.,2.]:
    Q=np.linalg.matrix_power(np.linalg.inv(np.eye(5)+strength*L),2)
    A=E.T@Q@E
    P=np.linalg.solve(A,E.T@Q)
    c=np.linalg.solve(A,np.ones(3))
    P+=np.outer(c/(c.sum()), np.ones(5)-P.sum(0))
    w=np.einsum("ai,ocij,bj->ocab",P,z["t2_b1_w"],P)
    print("projection",strength,P,
          "norm ratios",np.quantile(np.linalg.norm(w.reshape(24,-1),axis=1)/
                                   np.linalg.norm(z["t2_b1_w"].reshape(24,-1),axis=1),[0,.25,.5,.75,1]))
