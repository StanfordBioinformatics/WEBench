# WHY: Derive a norm-calibration correction from classifier-weight geometry alone; no inputs or activations are used.
import numpy as np
D=np.load("/work/weight_analysis.npz")
F,b,A,c,y=(D[k] for k in ["F","b","A","c","y"])
F=F-F.mean(axis=0)
G=F@F.T
e,U=np.linalg.eigh(G)
keep=e>1e-10
rho=float(np.median(e[keep]))
Gi=(U[:,keep]/e[keep])@U[:,keep].T
a=np.linalg.solve(G+rho*np.eye(20),y)
a-=a.mean()
v=a@F
bias=float(a@b)
q=np.diag(G)
print("Regularization (median nonzero Gram eigenvalue):",rho)
print("Coefficients:",a)
print("Contrast norm:",np.linalg.norm(v),"bias:",bias)
print("Squared-row-norm contrast:",a@q)
P=F.T@Gi@F
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for name,m0 in [
    ("minimum-shift",-F.min(axis=0)),
    ("uniform-shift",np.full(128,np.mean(-F.min(axis=0)))),
]:
    n=m0-P@m0
    correction=.5*(a@q)*n/(n@n)
    vc=v+correction
    print(name,
          "null residual",np.linalg.norm(F@n),
          "null norm",np.linalg.norm(n),
          "null min/max",n.min(),n.max(),
          "null positive count",np.sum(n>0))
    print("relative correction",np.linalg.norm(correction)/np.linalg.norm(v),
          "cosine",vc@v/np.linalg.norm(vc)/np.linalg.norm(v),
          "weight sum",vc.sum()/np.linalg.norm(vc),
          "bias",bias/np.linalg.norm(vc))
    print("signed normalized row alignments:", y*(F@vc)/(np.linalg.norm(F,axis=1)*np.linalg.norm(vc)))
    print("relative alignment residual:",np.linalg.norm(F@vc-F@v)/np.linalg.norm(F@v))
    # A geometric circumcenter identity, not a network response.
    center=n-.5*F.T@Gi@(q-q.mean())
    print("circumcenter orthogonality residual:",vc@center)
