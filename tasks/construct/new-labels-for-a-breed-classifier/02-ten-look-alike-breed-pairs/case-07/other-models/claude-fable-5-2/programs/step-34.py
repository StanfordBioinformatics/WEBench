# WHY: Weights-only robustness check in the Gaussian prototype model (Gram matrix of fc2 only; orthant integrals, no network run): accuracy of the plain mean-merge vs the offset-consistent merge when test-time prototypes are shrunk toward the mean (factor rho) and/or noise is inflated (tau), with offsets kept at their training-consistent values.
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc2_w = np.array(W['fc2_w'])
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
T = np.zeros((10,20)); cls_of = np.zeros(20,int)
for c,(a,b) in enumerate(classes): T[c,a]=1; T[c,b]=1; cls_of[a]=c; cls_of[b]=c
n=128; u1=np.ones(n)/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True); Wp = Wt - np.outer(Wt@u1,u1); Kp = Wp@Wp.T; kd=np.diag(Kp)
d2 = np.array([np.sum((Wp[a]-Wp[b])**2) for a,b in classes])
A = 0.5*T
def orth(m, C):
    k=len(m); return mvn.cdf(np.zeros(k), mean=-m, cov=C, maxpts=20000*k, abseps=2e-4, releps=2e-4)
def acc(A, beta, alpha0, tau, rho):
    means = rho*alpha0*Kp@A.T + beta[None,:]; cov = tau*alpha0*A@Kp@A.T
    out=[]
    for u in range(20):
        c=cls_of[u]; oth=[j for j in range(10) if j!=c]; M=np.zeros((9,10))
        for i,j in enumerate(oth): M[i,c]=1; M[i,j]=-1
        out.append(orth(M@means[u], M@cov@M.T+1e-10*np.eye(9)))
    return np.array(out)
alpha0 = 9.6
beta_plain = A@(-(alpha0/2)*kd)
t0=time.time()
for rho, tau in [(1.0,1.0),(0.8,1.0),(0.6,1.0),(0.8,1.6),(0.6,1.6),(0.6,2.4),(0.5,1.0)]:
    res = []
    for lam in [0.0, 0.5, 1.0, 1.5]:
        a_ = acc(A, beta_plain + lam*(alpha0/8)*d2, alpha0, tau, rho)
        res.append(a_)
    print("rho=%.1f tau=%.1f | plain %.3f | lam0.5 %.3f | OC(lam=1) %.3f | lam1.5 %.3f | per-class plain %s | per-class OC %s" % (
        rho, tau, res[0].mean(), res[1].mean(), res[2].mean(), res[3].mean(),
        np.round([res[0][list(cl)].mean() for cl in classes],2), np.round([res[2][list(cl)].mean() for cl in classes],2)))
print("time %.1fs" % (time.time()-t0))
