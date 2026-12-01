# WHY: Derive an affine sensor correction from posterior moments of A and beta.
# Only matrix algebra on weights and sensor-distribution moments is used.
import numpy as np
D = np.load("/work/evidence.npz")
post = np.load("/work/transform_posterior.npz")
p, w = post["params"], post["weights"]
C, mu, P = D["source_cov"], D["mu"], D["P"]
planes = D["planes"].astype(int)
EA = np.zeros((12,12))
EB = np.zeros((12,12))
Et = np.zeros(12)
EBbeta = np.zeros(12)
Ett = np.zeros((12,12))
EACA = np.zeros((12,12))
def make_AB(q):
    A = np.zeros((len(q),12,12))
    B = np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        co,si = np.cos(q[:,b]),np.sin(q[:,b])
        g = np.exp(q[:,6+b])
        A[:,i,i]=A[:,j,j]=g*co
        A[:,i,j]=-g*si
        A[:,j,i]=g*si
        B[:,i,i]=B[:,j,j]=co/g
        B[:,i,j]=si/g
        B[:,j,i]=-si/g
    return A,B
for start in range(0,len(p),5000):
    q = p[start:start+5000]
    wt = w[start:start+5000]
    A,B = make_AB(q)
    t = A@mu+q[:,12:]
    EA += np.einsum("n,nij->ij",wt,A)
    EB += np.einsum("n,nij->ij",wt,B)
    Et += wt@t
    EBbeta += np.einsum("n,nij,nj->i",wt,B,q[:,12:])
    Ett += np.einsum("n,ni,nj->ij",wt,t,t)
    EACA += np.einsum("n,nij->ij",wt,A@C@A.transpose(0,2,1))
Vt = Ett-np.outer(Et,Et)
Vnew = EACA+Vt
K = np.linalg.solve(Vnew,EA@C).T
R = P@(C-K@EA@C)@P.T
R = (R+R.T)/2
out = {k: np.array(D[k],dtype=np.float64) for k in
       ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"] = Et
out["P"] = P@K
np.savez("/work/answer.npz",**out)
np.savez("/work/posterior_affine_moments.npz",EA=EA,EB=EB,Et=Et,
         EBbeta=EBbeta,Vt=Vt,EACA=EACA,Vnew=Vnew,K=K,R=R)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
def quantiles(vals,prob=[.025,.5,.975]):
    ix = np.argsort(vals)
    return np.interp(prob,np.cumsum(w[ix]),vals[ix])
print("Full-covariance posterior:")
for b in range(6):
    print("pair",b,"angle mean/95% interval (degrees):",w@p[:,b]*180/np.pi,
          quantiles(p[:,b])*180/np.pi,
          "loggain mean/95% interval:",w@p[:,6+b],quantiles(p[:,6+b]))
print("Posterior offset means:",w@p[:,12:])
print("Posterior new-sensor population mean:",Et)
print("Evidence sample mean:",D["deploy_mean"])
print("Residual standardized uncertainty diagonal:",np.diag(R))
print("Residual standardized uncertainty eigenvalues:",np.linalg.eigvalsh(R))
print("First-layer weight-weighted residual variances:",
      np.diag(D["W1"]@R@D["W1"].T))
print("Submitted P:\n",out["P"])
print("Finite:",all(np.all(np.isfinite(v)) for v in out.values()))
print("Maximum absolute submitted entry:",max(np.max(np.abs(v)) for v in out.values()))
