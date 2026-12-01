# WHY: Weights-only model study (no network run): in the Gaussian prototype model defined by the fc2 Gram matrix, find a near-optimal linear 10-class head by maximising a closed-form pairwise objective (sum of log Phi of class-pair margins), then compare exact orthant-integral accuracies of plain mean-merge, offset-corrected merge (lam=1) and this optimised head, at the offset-implied noise level alpha0 and at higher test-like noise (tau*alpha0).
import numpy as np, time
from scipy.stats import multivariate_normal as mvn, norm
from scipy.optimize import minimize
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc2_w = np.array(W['fc2_w']); fc2_b = np.array(W['fc2_b'])
classes = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
T = np.zeros((10,20)); cls_of = np.zeros(20,int)
for c,(a,b) in enumerate(classes):
    T[c,a]=1; T[c,b]=1; cls_of[a]=c; cls_of[b]=c
n=128; u1 = np.ones(n)/np.sqrt(n)
Wt = fc2_w - fc2_w.mean(0, keepdims=True); Wp = Wt - np.outer(Wt@u1, u1); Kp = Wp@Wp.T; kd = np.diag(Kp)
d2 = np.array([np.sum((Wp[a]-Wp[b])**2) for a,b in classes])

def orth(m, C):
    k = len(m)
    return mvn.cdf(np.zeros(k), mean=-m, cov=C, maxpts=20000*k, abseps=2e-4, releps=2e-4)
def acc_head(A, beta, alpha0, tau):
    # head scores = A z' + beta where z' = Wp x (centered, ones removed), x = alpha0*w_u + noise(var tau*alpha0)
    means = alpha0*Kp@A.T + beta[None,:]       # [20,10]
    cov = tau*alpha0*A@Kp@A.T
    out=[]
    for u in range(20):
        c = cls_of[u]; oth=[j for j in range(10) if j!=c]
        M = np.zeros((9,10))
        for i,j in enumerate(oth): M[i,c]=1; M[i,j]=-1
        out.append(orth(M@means[u], M@cov@M.T + 1e-10*np.eye(9)))
    return np.array(out)

pairs = [(u, cls_of[u], cp) for u in range(20) for cp in range(10) if cp != cls_of[u]]
def pair_obj(theta, alpha0, tau):
    A = theta[:200].reshape(10,20); beta = theta[200:]
    means = alpha0*Kp@A.T + beta[None,:]
    AK = A@Kp; Gm = AK@A.T
    tot = 0.0
    for (u,c,cp) in pairs:
        m = means[u,c]-means[u,cp]
        s2 = tau*alpha0*(Gm[c,c]+Gm[cp,cp]-2*Gm[c,cp])
        tot += norm.logcdf(m/np.sqrt(s2+1e-12))
    return -tot/len(pairs)

A_plain = 0.5*T
for alpha0 in [9.7]:
    beta_plain = A_plain@(-(alpha0/2)*kd)
    beta_oc = beta_plain + (alpha0/8)*d2
    heads = {"plain": (A_plain, beta_plain), "OC": (A_plain, beta_oc)}
    for tau_train in [1.0, 2.0]:
        th0 = np.concatenate([A_plain.ravel(), beta_oc])
        t0=time.time()
        res = minimize(pair_obj, th0, args=(alpha0, tau_train), method="L-BFGS-B", options={"maxiter":400, "maxfun":200000})
        A_opt = res.x[:200].reshape(10,20); b_opt = res.x[200:]
        heads["opt@tau%.0f"%tau_train] = (A_opt, b_opt)
        print("optimised head for tau_train=%.1f: obj %.4f -> %.4f (%d its, %.1fs)" % (tau_train, pair_obj(th0, alpha0, tau_train), res.fun, res.nit, time.time()-t0))
    for tau in [1.0, 1.6, 2.4]:
        line = "alpha0=%.1f tau_test=%.1f (alpha_eff=%.2f):" % (alpha0, tau, alpha0/tau)
        accs = {}
        for name,(A,b) in heads.items():
            accs[name] = acc_head(A,b,alpha0,tau)
            line += "  %s %.3f" % (name, accs[name].mean())
        print(line)
        for name in heads:
            print("     per-class %-10s" % name, np.array([accs[name][list(cl)].mean() for cl in classes]))
    # how different is the optimised head from the plain merge direction?
    for name in ["opt@tau1","opt@tau2"]:
        A,b = heads[name]
        V = A@Wp; S = A_plain@Wp
        cos = [float(V[c]@S[c]/np.linalg.norm(V[c])/np.linalg.norm(S[c])) for c in range(10)]
        print(name, "cos(row, mean-merge row) per class:", np.round(cos,3), " row norms:", np.round(np.linalg.norm(V,axis=1),3), " mean-merge norms:", np.round(np.linalg.norm(S,axis=1),3))
