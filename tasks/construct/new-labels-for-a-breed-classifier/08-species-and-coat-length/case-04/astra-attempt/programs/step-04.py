# WHY: Derive and inspect the affine weight-space transport, without evaluating any network.
import numpy as np
z=np.load("/work/group_geometry.npz")
A=np.asarray(W["fc2_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
M,E,P,Ac,G,R=[z[k] for k in ("M","E","P","Ac","G","R")]
Q=np.eye(20)-E@M
lam=float(z["lam"])
T=M@P-G@R.T@np.linalg.solve(R@R.T+lam*np.eye(20),Q)
N=T@A
nb=T@b
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("transport row sums:",T.sum(axis=1))
print("transport:\n",T)
print("transported bias:",nb)
print("filtered row coordinate sums:",N.sum(axis=1))
print("affine transport consistency:",np.max(np.abs(N-G@z["F"])))
print("regularized system condition:",np.linalg.cond(R@R.T+lam*np.eye(20)))
q=np.sum(Ac*Ac,axis=1)
print("centroid metric correction:",
      .5*(T@q-np.diag(G@z["F"]@G.T)))
print("uncorrected centroid within-group dispersion:",.5*(M@q-np.sum(G*G,axis=1)))
print("group counts:",E.sum(axis=0))
np.savez("/work/affine_transport.npz",T=T,N=N,nb=nb,lam=lam)
